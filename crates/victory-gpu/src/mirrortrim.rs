//! A bound on how much of the two-sided copies' CPU mirrors stays in the
//! process's working set (`VICTORY_MIRROR_RESIDENT_MB=<MiB>`, read once at
//! launch; off by default).
//!
//! A copy with two sides ([`crate::shadow`]'s `Card`) keeps a CPU mirror
//! (`CardCpu::File` with `VICTORY_CARD_CPU_FILE=1`, a view of a temporary
//! file; `CardCpu::Private` with `VICTORY_CARD_CPU_HEAP=1`). Its first use
//! copies the whole title buffer into it, so every page of every mirror is
//! touched once and stays in the working set: 3.7 GB of mirrors in the
//! owner's run of 2026-12-01 (`file_mib=3719`), most of it bytes nothing reads
//! again until the title writes that buffer.
//!
//! With the switch, a thread of its own measures every few seconds
//! (`VICTORY_MIRROR_TRIM_MS`, 2000 by default) how many of the mirrors' pages
//! are in the working set, 4 MiB at a time (`QueryWorkingSetEx`: no page is
//! touched to find out). Above the budget it takes the coldest chunks out of
//! the working set until the mirrors are under it again: those not found
//! back in the working set since they were last taken out, longest first.
//! At most `VICTORY_MIRROR_TRIM_STEP_MB` (256 by default) is taken out a
//! scan, so the first scans, which find gigabytes over the budget, spread
//! the writes over many seconds instead of one burst beside the title's own
//! streaming. A file's chunk is written to the file first (`FlushViewOfFile`, unless
//! `VICTORY_MIRROR_TRIM_FLUSH=0`), so its pages leave as clean pages, which
//! count as free memory at once (the standby list), not as modified pages
//! waiting for the writer. Then `VirtualUnlock` on the unlocked range, the
//! documented way to take pages out of a working set (as
//! `pipeline::library` does with its mapped file).
//!
//! Nothing is thrown away: no byte of a mirror changes. A page taken out comes
//! back on the next read or write of it, from the standby or modified list
//! (a soft fault) or from the file or page file (a hard fault) if the memory
//! went to something else meanwhile. Every reader of a mirror therefore sees
//! the bytes it would have seen without the switch; what the switch trades
//! is working set for page faults on mirrors read again. The mirrors are
//! never given to D3D12, so the card never reads these pages.
//!
//! The thread holds a region only under its lock, and a mirror's owner
//! retires the region under the same lock before the memory is unmapped or
//! freed ([`Registration`]), so no call is made on memory that is gone.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// The grain of measuring and trimming: 4 MiB, 1,024 pages of 4 KiB.
const CHUNK: usize = 4 << 20;
const PAGE: usize = 4096;

/// The budget in bytes, if the switch is on (`VICTORY_MIRROR_RESIDENT_MB`;
/// 0 is a budget too: every mirror page found in the working set is taken
/// out).
pub(crate) fn budget() -> Option<u64> {
    static BUDGET: OnceLock<Option<u64>> = OnceLock::new();
    *BUDGET.get_or_init(|| {
        let mb = std::env::var("VICTORY_MIRROR_RESIDENT_MB").ok()?.trim().parse::<u64>().ok()?;
        tracing::info!(
            budget_mb = mb,
            period_ms = period_ms(),
            step_mb = step() >> 20,
            flush = flush(),
            "CPU mirrors of two-sided copies: pages kept in the working set bounded (VICTORY_MIRROR_RESIDENT_MB)"
        );
        Some(mb << 20)
    })
}

fn period_ms() -> u64 {
    static MS: OnceLock<u64> = OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_MIRROR_TRIM_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(2000).max(250)
    })
}

fn step() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        std::env::var("VICTORY_MIRROR_TRIM_STEP_MB").ok().and_then(|v| v.trim().parse::<u64>().ok()).filter(|&mb| mb > 0).unwrap_or(256)
    }) << 20
}

fn flush() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_MIRROR_TRIM_FLUSH").map_or(true, |v| v.trim() != "0"))
}

/// What the trimming did since the start, and what it measured last:
/// mirror bytes registered, bytes found in the working set at the last
/// scan, bytes taken out, bytes found back in chunks taken out before
/// (reads and writes of trimmed mirrors), scans, and the microseconds of
/// the last scan.
pub(crate) static STATS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
const REGISTERED: usize = 0;
const RESIDENT: usize = 1;
const TRIMMED: usize = 2;
const REFAULTED: usize = 3;
const SCANS: usize = 4;
const SCAN_US: usize = 5;

/// One chunk's history: the scan it was last taken out at (0: not since
/// it was last found back), and the last scan that found it back after it
/// was taken out (0: never; such chunks are the coldest known).
#[derive(Clone, Copy, Default)]
struct Chunk {
    trimmed_at: u64,
    hot_at: u64,
}

/// A mirror's memory, as the trimming thread sees it.
pub(crate) struct Region {
    at: usize,
    len: usize,
    /// A view of a file, which can be written out before its pages go.
    file: bool,
    /// Whether the memory is still there; set false by its owner before
    /// it unmaps or frees the memory, under the lock every use takes.
    alive: Mutex<bool>,
    chunks: Mutex<Vec<Chunk>>,
}

impl Region {
    fn chunks(&self) -> usize {
        self.len.div_ceil(CHUNK)
    }

    fn chunk_span(&self, i: usize) -> (usize, usize) {
        let from = i * CHUNK;
        (self.at + from, (self.len - from).min(CHUNK))
    }
}

/// The mirrors registered, for the thread to look through.
pub(crate) struct Registry {
    regions: Mutex<Vec<Weak<Region>>>,
    scan: AtomicU64,
}

static GLOBAL: Registry = Registry::new();

impl Registry {
    pub(crate) const fn new() -> Self {
        Self { regions: Mutex::new(Vec::new()), scan: AtomicU64::new(0) }
    }

    fn add(&self, at: usize, len: usize, file: bool) -> Registration {
        let region = Arc::new(Region {
            at,
            len,
            file,
            alive: Mutex::new(true),
            chunks: Mutex::new(vec![Chunk::default(); len.div_ceil(CHUNK)]),
        });
        let mut regions = self.regions.lock().unwrap_or_else(|e| e.into_inner());
        regions.retain(|w| w.strong_count() > 0);
        regions.push(Arc::downgrade(&region));
        STATS[REGISTERED].fetch_add(len as u64, Ordering::Relaxed);
        Registration(region)
    }

    /// One look through the mirrors: measure, then take the coldest chunks
    /// out until those measured in the working set are within `budget`
    /// bytes, or `step` bytes or more were taken out. Returns the bytes found
    /// in the working set and the bytes taken out.
    pub(crate) fn scan(&self, budget: u64, step: u64, flush: bool) -> (u64, u64) {
        let started = std::time::Instant::now();
        let scan = self.scan.fetch_add(1, Ordering::Relaxed) + 1;
        let regions: Vec<Arc<Region>> = {
            let mut regions = self.regions.lock().unwrap_or_else(|e| e.into_inner());
            regions.retain(|w| w.strong_count() > 0);
            regions.iter().filter_map(Weak::upgrade).collect()
        };
        // (region, chunk, resident bytes, last found back)
        let mut found: Vec<(usize, usize, u64, u64)> = Vec::new();
        let mut resident = 0u64;
        let mut refaulted = 0u64;
        let mut answers = vec![[0usize; 2]; CHUNK / PAGE];
        for (r, region) in regions.iter().enumerate() {
            for i in 0..region.chunks() {
                let alive = region.alive.lock().unwrap_or_else(|e| e.into_inner());
                if !*alive {
                    break;
                }
                let (at, len) = region.chunk_span(i);
                let bytes = resident_bytes(at, len, &mut answers);
                drop(alive);
                let mut chunks = region.chunks.lock().unwrap_or_else(|e| e.into_inner());
                let chunk = &mut chunks[i];
                if bytes > 0 && chunk.trimmed_at != 0 {
                    // Read or written since it was taken out.
                    refaulted += bytes;
                    chunk.trimmed_at = 0;
                    chunk.hot_at = scan;
                }
                if bytes > 0 {
                    found.push((r, i, bytes, chunk.hot_at));
                    resident += bytes;
                }
            }
        }
        let mut trimmed = 0u64;
        if resident > budget {
            // Coldest first; of equally cold ones, the biggest.
            found.sort_by(|a, b| a.3.cmp(&b.3).then(b.2.cmp(&a.2)));
            let mut left = resident;
            for &(r, i, bytes, _) in &found {
                if left <= budget || trimmed >= step {
                    break;
                }
                let region = &regions[r];
                let alive = region.alive.lock().unwrap_or_else(|e| e.into_inner());
                if !*alive {
                    continue;
                }
                let (at, len) = region.chunk_span(i);
                take_out(at, len, flush && region.file);
                drop(alive);
                region.chunks.lock().unwrap_or_else(|e| e.into_inner())[i].trimmed_at = scan;
                left -= bytes;
                trimmed += bytes;
            }
        }
        STATS[RESIDENT].store(resident, Ordering::Relaxed);
        STATS[TRIMMED].fetch_add(trimmed, Ordering::Relaxed);
        STATS[REFAULTED].fetch_add(refaulted, Ordering::Relaxed);
        STATS[SCANS].fetch_add(1, Ordering::Relaxed);
        STATS[SCAN_US].store(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        (resident, trimmed)
    }
}

/// A mirror registered for trimming; dropping it (before the memory goes)
/// retires the region, waiting for a call the thread is making on it.
pub(crate) struct Registration(Arc<Region>);

impl Drop for Registration {
    fn drop(&mut self) {
        *self.0.alive.lock().unwrap_or_else(|e| e.into_inner()) = false;
        STATS[REGISTERED].fetch_sub(self.0.len as u64, Ordering::Relaxed);
    }
}

/// `[at, at + len)`, a mirror's memory, is to be kept within the budget, if
/// the switch is on. The registration must be dropped before the memory is
/// unmapped or freed.
pub(crate) fn register(at: usize, len: usize, file: bool) -> Option<Registration> {
    let budget = budget()?;
    if len == 0 {
        return None;
    }
    start(budget);
    Some(GLOBAL.add(at, len, file))
}

fn start(budget: u64) {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let period = std::time::Duration::from_millis(period_ms());
        let (step, flush) = (step(), flush());
        let spawned = std::thread::Builder::new().name("victory-mirror-trim".into()).spawn(move || {
            let mut last_said = 0u64;
            loop {
                std::thread::sleep(period);
                let (resident, trimmed) = GLOBAL.scan(budget, step, flush);
                let scans = STATS[SCANS].load(Ordering::Relaxed);
                // Said when it took something out, and every 30th scan.
                if trimmed > 0 || scans >= last_said + 30 {
                    last_said = scans;
                    tracing::info!(
                        registered_mib = STATS[REGISTERED].load(Ordering::Relaxed) >> 20,
                        resident_mib = resident >> 20,
                        trimmed_mib = trimmed >> 20,
                        trimmed_total_mib = STATS[TRIMMED].load(Ordering::Relaxed) >> 20,
                        found_back_total_mib = STATS[REFAULTED].load(Ordering::Relaxed) >> 20,
                        scan_ms = STATS[SCAN_US].load(Ordering::Relaxed) / 1000,
                        "CPU mirrors in the working set (VICTORY_MIRROR_RESIDENT_MB)"
                    );
                }
            }
        });
        if let Err(error) = spawned {
            tracing::warn!(%error, "mirror trimming thread not started; mirrors stay as they are");
        }
    });
}

/// Bytes of `[at, at + len)` in the working set, by asking about each page
/// (no page is touched).
fn resident_bytes(at: usize, len: usize, answers: &mut Vec<[usize; 2]>) -> u64 {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let pages = len.div_ceil(PAGE);
    answers.clear();
    answers.extend((0..pages).map(|p| [at + p * PAGE, 0]));
    // SAFETY: our own process; `answers` holds `pages` entries of two words
    // (PSAPI_WORKING_SET_EX_INFORMATION), which the call fills in.
    let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), answers.as_mut_ptr().cast(), (pages * 16) as u32) } != 0;
    if !ok {
        return 0;
    }
    // Bit 0 of the answer: the page is in the working set.
    answers.iter().filter(|a| a[1] & 1 != 0).count() as u64 * PAGE as u64
}

/// Takes `[at, at + len)` out of the working set, written to its file first
/// if `flush`. The bytes stay as they are.
fn take_out(at: usize, len: usize, flush: bool) {
    use windows_sys::Win32::System::Memory::{FlushViewOfFile, VirtualUnlock};
    // SAFETY: live memory of ours (the caller holds the region's lock, under
    // which its owner retires it before unmapping or freeing it). Unlocking
    // pages that are not locked fails, as expected, and takes them out of
    // the working set; flushing writes the view's changed pages to its file.
    unsafe {
        if flush {
            FlushViewOfFile(at as *const _, len);
        }
        VirtualUnlock(at as *const _, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    /// Each chunk's bytes in the working set.
    fn per_chunk(at: usize, len: usize) -> Vec<u64> {
        let mut answers = Vec::new();
        (0..len.div_ceil(CHUNK)).map(|i| {
            let from = i * CHUNK;
            resident_bytes(at + from, (len - from).min(CHUNK), &mut answers)
        }).collect()
    }

    fn byte(i: usize, seed: u8) -> u8 {
        (i as u32).wrapping_mul(2_654_435_761).to_le_bytes()[2] ^ seed
    }

    /// Writes the pattern of `seed` over `data[range]` (by offset in `data`).
    fn fill(data: &mut [u8], range: std::ops::Range<usize>, seed: u8) {
        for i in range {
            data[i] = byte(i, seed);
        }
    }

    /// Reads `data[range]` back against the pattern of `seed`.
    fn check(data: &[u8], range: std::ops::Range<usize>, seed: u8) {
        for i in range {
            assert_eq!(data[i], byte(i, seed), "byte {i} changed");
        }
    }

    /// Bytes survive every trim, the working set stays within the budget
    /// after a scan, and the chunks read again since a trim are the ones kept.
    fn bounded_and_unchanged(file: bool) {
        const LEN: usize = 64 * MIB + 3 * PAGE; // 17 chunks, the last a partial one
        let folder = tempfile::tempdir().unwrap();
        let mut storage = None;
        let at = if file {
            let mut s = crate::fileback::MappedStorage::new(folder.path(), LEN).unwrap();
            let at = s.as_mut_ptr() as usize;
            storage = Some(s);
            at
        } else {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            // SAFETY: fresh pages, freed at the end of the test.
            let at = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
            assert_ne!(at, 0);
            at
        };
        // SAFETY: LEN bytes of ours until the end of the test.
        let data = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
        let registry = Registry::new();
        let registration = registry.add(at, LEN, file);
        fill(data, 0..LEN, 0x5a);
        let before: u64 = per_chunk(at, LEN).iter().sum();
        assert!(before >= (LEN as u64) * 9 / 10, "the filled mirror is in the working set ({before} bytes)");

        // At most a step a scan: one chunk here.
        let (_, trimmed) = registry.scan(0, CHUNK as u64, true);
        assert_eq!(trimmed, CHUNK as u64, "one step");
        check(data, 0..LEN, 0x5a);

        // A budget of two chunks: measured after the scan, within it.
        let budget = 2 * CHUNK as u64;
        let (resident, trimmed) = registry.scan(budget, u64::MAX, true);
        assert!(resident >= before * 9 / 10);
        assert!(trimmed >= resident - budget);
        let after: u64 = per_chunk(at, LEN).iter().sum();
        assert!(after <= budget, "working set of the mirror after the scan: {after} bytes, budget {budget}");
        check(data, 0..LEN, 0x5a);

        // Everything out; every chunk but 3 and 11 read, and seen back by a
        // scan; then 3 and 11 written. The next scan finds those two back
        // last, so with room for two chunks they are the ones kept.
        registry.scan(0, u64::MAX, true);
        assert_eq!(per_chunk(at, LEN).iter().sum::<u64>(), 0, "budget 0 leaves nothing in");
        let chunks = LEN.div_ceil(CHUNK);
        let span = |c: usize| c * CHUNK..((c + 1) * CHUNK).min(LEN);
        for c in (0..chunks).filter(|c| ![3, 11].contains(c)) {
            check(data, span(c), 0x5a);
        }
        let (resident, trimmed) = registry.scan(u64::MAX, u64::MAX, true);
        assert_eq!(trimmed, 0);
        assert_eq!(resident, (LEN - 2 * CHUNK) as u64, "the chunks read came back, the others did not");
        for c in [3usize, 11] {
            fill(data, span(c), 0x5a);
        }
        registry.scan(2 * CHUNK as u64, u64::MAX, true);
        let kept = per_chunk(at, LEN);
        assert_eq!(kept[3], CHUNK as u64, "the chunk found back last is kept: {kept:?}");
        assert_eq!(kept[11], CHUNK as u64, "the chunk found back last is kept: {kept:?}");
        assert_eq!(kept.iter().sum::<u64>(), 2 * CHUNK as u64, "{kept:?}");
        check(data, 0..LEN, 0x5a);

        // New bytes written after a trim are the ones read after the next.
        registry.scan(0, u64::MAX, true);
        fill(data, 0..LEN, 0xc3);
        registry.scan(0, u64::MAX, false);
        check(data, 0..LEN, 0xc3);

        // Retired before the memory goes: a scan no longer touches it.
        drop(registration);
        assert_eq!(registry.scan(0, u64::MAX, true), (0, 0));
        if let Some(storage) = storage {
            drop(storage);
            assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 0);
        } else {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: the base of the allocation above, released once.
            unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
        }
    }

    #[test]
    fn file_mirror_bounded_and_unchanged() {
        bounded_and_unchanged(true);
    }

    #[test]
    fn private_mirror_bounded_and_unchanged() {
        bounded_and_unchanged(false);
    }

    /// A scan racing the owner's retirement never calls into freed memory:
    /// many mirrors made, written and dropped while another thread scans
    /// with budget 0.
    #[test]
    fn retirement_races_scans() {
        let folder = tempfile::tempdir().unwrap();
        let registry = Arc::new(Registry::new());
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let scanner = {
            let (registry, stop) = (registry.clone(), stop.clone());
            std::thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    registry.scan(0, u64::MAX, true);
                }
            })
        };
        for round in 0..200u32 {
            let len = (1 + round as usize % 3) * CHUNK + PAGE;
            let mut storage = crate::fileback::MappedStorage::new(folder.path(), len).unwrap();
            let at = storage.as_mut_ptr() as usize;
            let registration = registry.add(at, len, true);
            // SAFETY: len bytes of ours while `storage` lives.
            let data = unsafe { std::slice::from_raw_parts_mut(at as *mut u8, len) };
            fill(data, 0..len, round as u8);
            check(data, 0..len, round as u8);
            drop(registration);
            drop(storage);
        }
        stop.store(true, Ordering::Relaxed);
        scanner.join().unwrap();
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 0);
    }
}
