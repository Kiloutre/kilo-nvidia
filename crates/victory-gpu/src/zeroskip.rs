//! Zero pages that cost no memory (`VICTORY_ZERO_SKIP=1`; off by default).
//!
//! A page census of the running game (2026-12-01, pid 28880) found 3.4 GiB
//! of the layer's resident pages all zero; 1.6 GiB of them in the CPU sides
//! of the host copies in the card's memory ([`crate::shadow`]'s `CardCpu`,
//! the temp-file "CPU mirrors"). Those pages are zero because the title's
//! memory is zero there, and the first refresh of the copy wrote its zeros
//! into a fresh mapping: every page it wrote became a dirty page of the
//! process, whatever it held.
//!
//! A fresh allocation (a new `VirtualAlloc`, a new view of a new temporary
//! file) already reads as zero, page by page, without being in memory. So a
//! copy into it can leave out each 4 KiB page whose source is all zero, as
//! long as the destination page was never written since it was made: it
//! reads as the zeros the source holds. [`Fresh`] keeps one bit per 4 KiB
//! page of a destination: written (by [`copy`], or by a writer that said so
//! with [`Fresh::touch`]) or not.
//!
//! What stays correct:
//! - a later non-zero source page is written, and the page is noted written;
//! - a later zero source page over a page written before is written (its
//!   zeros land), as before;
//! - a page that is in the working set, even one never noted written (a
//!   writer that did not say so), is compared with the source as it is and
//!   written when it differs: only a page that is neither noted written nor
//!   resident is left out. (A page a writer that did not say so wrote and
//!   that the system then trimmed out of the working set is the one case
//!   this cannot see: every writer of these copies' CPU sides says so.)
//! - a reader of a page never written reads zeros (the system's), so readers
//!   need do nothing; [`zero_source`] lets the sender read a static zero page
//!   instead of touching (and so faulting in) the destination's.
//!
//! Nothing is decommitted or discarded: a page written once keeps its memory
//! (`MEM_RESET` does not promise zeros on the next read, and the file-backed
//! views cannot be decommitted).

use std::sync::atomic::{AtomicU64, Ordering};

/// The kernel's page.
pub(crate) const PAGE: usize = 4096;

/// Since the start: bytes of zero source left out (never written), bytes
/// written, and pages left out after a look at the working set.
pub(crate) static STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// [`STATS`] of the one-sided host copies ([`shared_on`]).
pub(crate) static SHARED_STATS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Whether copies into the fresh buffers of one-sided host copies of title
/// memory leave out zero pages (`VICTORY_ZERO_SKIP_SHARED=1`; off by
/// default; apart from [`on`]).
///
/// Those copies have no card side: their buffer, a write-back system-memory
/// buffer of their own (`Host::shared_buffer_own`, the page census's ~400
/// private blocks of 1-16 MB, 69% zero), is what shaders read. Shaders may
/// write it too, so a copy leaves pages out only while no shader write was
/// ever declared for it, and no store by address kept (`Shadow::fresh`):
/// from the first such declaration on, it writes every page as before.
/// Pooled pieces (up to 4 MiB, cut from 64 MiB blocks and zeroed by the CPU
/// on reuse) and buffers made ahead are not fresh and are left as they are.
///
/// It saves memory only where the driver does not put such a buffer in
/// memory as it makes it: the AMD driver on the helper PC does (test
/// `d3d12_write_back_buffers_physical_cost`), so there it saves nothing.
pub(crate) fn shared_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::live_once!("VICTORY_ZERO_SKIP_SHARED", ON, |live| crate::live::var_os(&live, "VICTORY_ZERO_SKIP_SHARED").is_some_and(|v| v == "1"))
}

/// Whether copies into fresh CPU sides leave out zero pages
/// (`VICTORY_ZERO_SKIP=1`). Read when a copy is made: a copy made while it
/// was off keeps writing every page.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::live_once!("VICTORY_ZERO_SKIP", ON, |live| crate::live::var_os(&live, "VICTORY_ZERO_SKIP").is_some_and(|v| v == "1"))
}

/// Which 4 KiB pages of a fresh destination of `len` bytes were written
/// (a set bit) since it was made.
pub(crate) struct Fresh {
    written: Box<[AtomicU64]>,
    len: usize,
    /// Where [`copy`] and [`put`] count ([`STATS`] or [`SHARED_STATS`]).
    stats: &'static [AtomicU64; 3],
}

impl Fresh {
    /// A destination of `len` bytes that reads as zero and was never written.
    /// Its first byte must lie at the start of a kernel page.
    pub(crate) fn new(len: usize) -> Self {
        let pages = len.div_ceil(PAGE);
        Self { written: (0..pages.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(), len, stats: &STATS }
    }

    /// [`Fresh::new`] for a one-sided host copy's buffer ([`shared_on`]):
    /// counted in [`SHARED_STATS`].
    pub(crate) fn shared(len: usize) -> Self {
        Self { stats: &SHARED_STATS, ..Self::new(len) }
    }

    /// The bytes it is of.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Offsets `[from, to)` are (about to be) written: their pages are no
    /// longer zero for sure. Call it before the write.
    pub(crate) fn touch(&self, from: usize, to: usize) {
        let to = to.min(self.len);
        if from >= to {
            return;
        }
        let (first, last) = (from / PAGE, (to - 1) / PAGE);
        let mut page = first;
        while page <= last {
            let word = page / 64;
            let bit = page % 64;
            let n = (64 - bit).min(last - page + 1);
            let mask = if n == 64 { u64::MAX } else { ((1u64 << n) - 1) << bit };
            // (Already set: no write to the cache line.)
            if self.written[word].load(Ordering::Relaxed) & mask != mask {
                self.written[word].fetch_or(mask, Ordering::AcqRel);
            }
            page += n;
        }
    }

    /// Whether page `page` (of the destination) was never written.
    pub(crate) fn untouched(&self, page: usize) -> bool {
        self.written.get(page / 64).is_some_and(|w| w.load(Ordering::Acquire) >> (page % 64) & 1 == 0)
    }

    /// Pages never written, of all.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn untouched_pages(&self) -> usize {
        let pages = self.len.div_ceil(PAGE);
        pages - self.written.iter().map(|w| w.load(Ordering::Relaxed).count_ones() as usize).sum::<usize>()
    }
}

fn all_zero(bytes: &[u8]) -> bool {
    // (Eight at a time: the compiler makes this wide.)
    // SAFETY: any eight bytes are a valid u64.
    let (head, words, tail) = unsafe { bytes.align_to::<u64>() };
    head.iter().all(|&b| b == 0) && words.iter().all(|&w| w == 0) && tail.iter().all(|&b| b == 0)
}

/// Of the kernel pages at `pages` (addresses), whether each is in the
/// working set (`true` too where the system could not say).
fn resident(pages: &[usize], out: &mut Vec<bool>) {
    use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    out.clear();
    if pages.is_empty() {
        return;
    }
    // SAFETY: plain data.
    let mut info: Vec<PSAPI_WORKING_SET_EX_INFORMATION> = pages
        .iter()
        .map(|&at| {
            let mut entry: PSAPI_WORKING_SET_EX_INFORMATION = unsafe { std::mem::zeroed() };
            entry.VirtualAddress = at as *mut _;
            entry
        })
        .collect();
    // SAFETY: a nonempty slice of the structures the query fills, in our own process.
    let asked = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), info.as_mut_ptr().cast(), size_of_val(&info[..]) as u32) != 0 };
    // SAFETY: bit 0 of the flags says whether the page is valid in the working set.
    out.extend(info.iter().map(|e| !asked || unsafe { e.VirtualAttributes.Flags } & 1 != 0));
}

/// Copies `len` bytes of title memory at `src` (pages that are not there
/// read as zeros, as [`crate::host::copy_mapped`] reads them) to offset
/// `at` of the fresh destination whose first byte is `base`, as [`put`]
/// puts them. Returns the bytes left out.
///
/// # Safety
/// `base + at .. base + at + len` lies inside the destination `fresh`
/// describes, which is mapped and writable, and nothing else writes those
/// bytes meanwhile.
pub(crate) unsafe fn copy(base: *mut u8, fresh: &Fresh, at: usize, src: *const u8, len: usize) -> usize {
    thread_local! {
        static BOUNCE: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    /// Read from the source at a time.
    const CHUNK: usize = 64 << 10;
    let end = (at + len).min(fresh.len());
    if at >= end {
        return 0;
    }
    let mut skipped = 0usize;
    BOUNCE.with_borrow_mut(|bounce| {
        bounce.resize(CHUNK, 0);
        let mut from = at;
        while from < end {
            // Up to the next chunk line of the destination.
            let to = ((from / CHUNK + 1) * CHUNK).min(end);
            let n = to - from;
            crate::host::copy_mapped(bounce.as_mut_ptr(), src.wrapping_add(from - at), n, false);
            // SAFETY: the caller's word.
            skipped += unsafe { put(base, fresh, from, &bounce[..n]) };
            from = to;
        }
    });
    skipped
}

/// Puts `bytes` at offset `at` of the fresh destination whose first byte is
/// `base`, leaving out each 4 KiB page whose part of `bytes` is all zero
/// while the destination's page was never written and is not in the
/// working set (or is, and holds zeros). The pages written are noted.
/// Returns the bytes left out.
///
/// # Safety
/// As [`copy`].
pub(crate) unsafe fn put(base: *mut u8, fresh: &Fresh, at: usize, bytes: &[u8]) -> usize {
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<usize>, Vec<usize>, Vec<bool>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
    }
    let end = (at + bytes.len()).min(fresh.len());
    if at >= end {
        return 0;
    }
    let mut skipped = 0usize;
    let mut looked_skipped = 0u64;
    SCRATCH.with_borrow_mut(|(candidates, pages, there)| {
        // Pages (offsets of their part) whose part is zero and which were never written.
        candidates.clear();
        let mut p = at;
        while p < end {
            let q = ((p / PAGE + 1) * PAGE).min(end);
            if fresh.untouched(p / PAGE) && all_zero(&bytes[p - at..q - at]) {
                candidates.push(p);
            }
            p = q;
        }
        pages.clear();
        pages.extend(candidates.iter().map(|&p| (base as usize + p) / PAGE * PAGE));
        resident(pages, there);
        let mut c = 0;
        let mut p = at;
        while p < end {
            let q = ((p / PAGE + 1) * PAGE).min(end);
            // SAFETY: inside the destination (the caller's word).
            let dst = unsafe { base.add(p) };
            if c < candidates.len() && candidates[c] == p {
                let in_memory = there[c];
                c += 1;
                if !in_memory {
                    skipped += q - p;
                    p = q;
                    continue;
                }
                // In memory though never noted written: as it is now.
                // SAFETY: inside the destination, resident.
                if all_zero(unsafe { std::slice::from_raw_parts(dst, q - p) }) {
                    looked_skipped += 1;
                    skipped += q - p;
                    p = q;
                    continue;
                }
            }
            fresh.touch(p, q);
            // SAFETY: inside the destination; `bytes` is the caller's, apart from it.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().add(p - at), dst, q - p) };
            p = q;
        }
    });
    fresh.stats[0].fetch_add(skipped as u64, Ordering::Relaxed);
    fresh.stats[1].fetch_add((end - at - skipped) as u64, Ordering::Relaxed);
    if looked_skipped != 0 {
        fresh.stats[2].fetch_add(looked_skipped, Ordering::Relaxed);
    }
    skipped
}

/// Whether every page that offsets `[at, at + bytes.len())` touch was never
/// written and `bytes` are all zero: the destination holds them already.
pub(crate) fn untouched_zero(fresh: &Fresh, at: usize, bytes: &[u8]) -> bool {
    if bytes.is_empty() {
        return true;
    }
    (at / PAGE..=(at + bytes.len() - 1) / PAGE).all(|p| fresh.untouched(p)) && all_zero(bytes)
}

/// Static zeros, for readers that would otherwise read pages never written
/// ([`zero_source`]): 64 KiB, so a run of such pages is a few moves.
pub(crate) static ZEROS: [u8; 64 << 10] = [0; 64 << 10];

/// Splits the move of `n` bytes from offset `a` of a fresh destination at
/// `base` to `to` into moves (from, to, n) where the pieces in pages never
/// written read from [`ZEROS`] instead: the destination's page is not
/// touched (a read of a page never written faults it into memory).
/// Neighbouring pieces of the same kind are one move (zeros up to 64 KiB).
pub(crate) fn zero_source(fresh: &Fresh, base: usize, a: usize, to: usize, n: usize, out: &mut Vec<(usize, usize, usize)>) {
    let zeros = ZEROS.as_ptr() as usize;
    let end = a + n;
    let mut p = a;
    // Whether the last move pushed here reads zeros (none pushed yet: None).
    let mut last_zero: Option<bool> = None;
    while p < end {
        let q = ((p / PAGE + 1) * PAGE).min(end);
        let dst = to + (p - a);
        let zero = fresh.untouched(p / PAGE);
        let joined = match (last_zero, out.last_mut()) {
            (Some(true), Some(last)) if zero && last.1 + last.2 == dst && last.0 - zeros + last.2 + (q - p) <= ZEROS.len() => {
                last.2 += q - p;
                true
            }
            (Some(false), Some(last)) if !zero && last.0 + last.2 == base + p && last.1 + last.2 == dst => {
                last.2 += q - p;
                true
            }
            _ => false,
        };
        if !joined {
            out.push((if zero { zeros } else { base + p }, dst, q - p));
        }
        last_zero = Some(zero);
        p = q;
    }
}

/// The 32-bit word at offset `offset` of a fresh destination at `base`:
/// zero without a read where its page was never written.
///
/// # Safety
/// The word lies inside the destination, which is mapped.
pub(crate) unsafe fn word(fresh: &Fresh, base: usize, offset: usize) -> u32 {
    if fresh.untouched(offset / PAGE) && fresh.untouched((offset + 3) / PAGE) {
        return 0;
    }
    // SAFETY: the caller's word.
    unsafe { ((base + offset) as *const u32).read_unaligned() }
}

#[cfg(test)]
mod tests {
    use super::{Fresh, PAGE, copy, zero_source};
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    fn fresh_memory(len: usize) -> *mut u8 {
        // SAFETY: a plain allocation of our own.
        let at = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!at.is_null());
        at
    }

    fn free(at: *mut u8) {
        // SAFETY: the base of a reservation of ours.
        unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) };
    }

    /// Of the destination's pages, which are in the working set.
    fn in_memory(at: *mut u8, len: usize) -> Vec<bool> {
        let pages: Vec<usize> = (0..len / PAGE).map(|p| at as usize + p * PAGE).collect();
        let mut out = Vec::new();
        super::resident(&pages, &mut out);
        out
    }

    fn held(at: *mut u8, len: usize) -> Vec<u8> {
        // SAFETY: the test's mapping (reading faults pages in: done last).
        unsafe { std::slice::from_raw_parts(at, len) }.to_vec()
    }

    /// A mostly zero source copied into a fresh destination: the zero pages
    /// stay out of memory, the rest is there, and it all reads back as the source.
    #[test]
    fn zero_pages_of_the_source_stay_out_of_memory() {
        const LEN: usize = 256 * PAGE;
        let mut source = vec![0u8; LEN];
        // Every eighth page holds bytes, and one byte at the end of page 101.
        for p in (0..LEN / PAGE).step_by(8) {
            source[p * PAGE + 17] = p as u8 | 1;
        }
        source[101 * PAGE + PAGE - 1] = 0x5a;
        let dst = fresh_memory(LEN);
        let fresh = Fresh::new(LEN);
        // SAFETY: the destination is ours and fresh.
        let skipped = unsafe { copy(dst, &fresh, 0, source.as_ptr(), LEN) };
        let written: Vec<bool> = (0..LEN / PAGE).map(|p| p % 8 == 0 || p == 101).collect();
        assert_eq!(skipped, written.iter().filter(|w| !**w).count() * PAGE);
        assert_eq!(fresh.untouched_pages(), written.iter().filter(|w| !**w).count());
        let there = in_memory(dst, LEN);
        for (p, (&w, &t)) in written.iter().zip(&there).enumerate() {
            assert!(!w || t, "page {p} written yet not in memory");
            assert!(w || !t, "page {p} of zeros in memory");
        }
        assert_eq!(held(dst, LEN), source);
        free(dst);
    }

    /// Writes that start and end inside pages, then refreshes that put
    /// non-zero bytes over pages left out, and zeros over pages written.
    #[test]
    fn later_writes_and_zeros_land() {
        const LEN: usize = 64 * PAGE;
        let dst = fresh_memory(LEN);
        let fresh = Fresh::new(LEN);
        let mut mirror = vec![0u8; LEN];
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = move |n: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as usize % n
        };
        for round in 0..400 {
            let at = random(LEN);
            let n = (random(3 * PAGE) + 1).min(LEN - at);
            let mut part = vec![0u8; n];
            if round % 3 != 0 {
                // Bytes in some pages only.
                for b in part.iter_mut().step_by(random(5000) + 1) {
                    *b = random(255) as u8 + 1;
                }
                if round % 7 == 0 {
                    part.fill(0);
                }
            }
            // SAFETY: inside the destination.
            unsafe { copy(dst, &fresh, at, part.as_ptr(), n) };
            mirror[at..at + n].copy_from_slice(&part);
            if round % 50 == 0 {
                assert_eq!(held(dst, LEN), mirror, "round {round}");
            }
        }
        assert_eq!(held(dst, LEN), mirror);
        free(dst);
    }

    /// Refreshing the same range again and again: a page that held bytes and
    /// is zero now is written (its zeros land), and pages of zeros never
    /// written stay out of memory however often they are refreshed.
    #[test]
    fn repeated_refreshes() {
        const LEN: usize = 32 * PAGE;
        let dst = fresh_memory(LEN);
        let fresh = Fresh::new(LEN);
        let mut source = vec![0u8; LEN];
        source[3 * PAGE] = 1;
        source[9 * PAGE + 100] = 2;
        for _ in 0..5 {
            // SAFETY: inside the destination.
            unsafe { copy(dst, &fresh, 0, source.as_ptr(), LEN) };
        }
        let there = in_memory(dst, LEN);
        assert_eq!(there.iter().filter(|t| **t).count(), 2, "{there:?}");
        // Page 3 goes to zero, page 20 gets a byte.
        source[3 * PAGE] = 0;
        source[20 * PAGE + 7] = 3;
        for _ in 0..3 {
            // SAFETY: inside the destination.
            unsafe { copy(dst, &fresh, 0, source.as_ptr(), LEN) };
        }
        let there = in_memory(dst, LEN);
        assert!(there[3] && there[9] && there[20]);
        assert_eq!(there.iter().filter(|t| **t).count(), 3);
        assert_eq!(held(dst, LEN), source);
        free(dst);
    }

    /// A page a writer put bytes in without saying so is not left out while
    /// it is in memory: the copy sees it differs and writes the source's zeros.
    #[test]
    fn an_unnoted_write_in_memory_is_overwritten() {
        const LEN: usize = 8 * PAGE;
        let dst = fresh_memory(LEN);
        let fresh = Fresh::new(LEN);
        // SAFETY: inside the destination.
        unsafe { dst.add(2 * PAGE + 5).write(0x77) };
        let source = vec![0u8; LEN];
        // SAFETY: inside the destination.
        unsafe { copy(dst, &fresh, 0, source.as_ptr(), LEN) };
        assert_eq!(held(dst, LEN), source);
        free(dst);
    }

    /// The sender's moves read zeros for pages never written and the
    /// destination for the rest, and leave the destination out of memory.
    #[test]
    fn sends_read_static_zeros_for_pages_never_written() {
        const LEN: usize = 16 * PAGE;
        let dst = fresh_memory(LEN);
        let fresh = Fresh::new(LEN);
        let mut source = vec![0u8; LEN];
        source[5 * PAGE + 9] = 9;
        // SAFETY: inside the destination.
        unsafe { copy(dst, &fresh, 0, source.as_ptr(), LEN) };
        let mut moves = Vec::new();
        let mut sent = vec![0xffu8; LEN];
        zero_source(&fresh, dst as usize, 100, sent.as_mut_ptr() as usize + 100, LEN - 200, &mut moves);
        assert_eq!(moves.iter().map(|m| m.2).sum::<usize>(), LEN - 200);
        // Zeros before page 5, page 5, zeros after: three moves.
        assert_eq!(moves.len(), 3, "{moves:?}");
        for &(from, to, n) in &moves {
            // SAFETY: sources are the static zeros or the destination; the target is `sent`.
            unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, n) };
        }
        assert_eq!(&sent[100..LEN - 100], &source[100..LEN - 100]);
        let there = in_memory(dst, LEN);
        assert_eq!(there.iter().filter(|t| **t).count(), 1, "{there:?}");
        // SAFETY: inside the destination.
        assert_eq!(unsafe { super::word(&fresh, dst as usize, 5 * PAGE + 8) }, 9 << 8);
        assert_eq!(unsafe { super::word(&fresh, dst as usize, 7 * PAGE) }, 0);
        free(dst);
    }

    /// Whether the driver puts a write-back system-memory buffer
    /// (`Host::shared_buffer_own`: the host copies of title buffers not in
    /// the card's memory, the census's 1-16 MB private blocks) in memory as
    /// it is made: if so, leaving zero pages of it unwritten saves nothing.
    /// Prints what it finds; asserts nothing about the driver.
    #[test]
    #[ignore = "needs a D3D12 device; prints the residency of a fresh write-back buffer"]
    fn d3d12_write_back_buffer_residency() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        const LEN: usize = 16 << 20;
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device");
            return;
        };
        let count = |at: *mut u8| in_memory(at, LEN).iter().filter(|t| **t).count();
        let (_buffer, data) = host.shared_buffer_own(LEN as u64).expect("a write-back buffer");
        // SAFETY: plain query of our own address.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        unsafe { VirtualQuery(data.cast(), &mut info, size_of_val(&info)) };
        eprintln!(
            "write-back buffer of {} pages at {data:p}: region {:#x} bytes, type {:#x}, protect {:#x}, allocation base {:p}",
            LEN / PAGE,
            info.RegionSize,
            info.Type,
            info.Protect,
            info.AllocationBase
        );
        eprintln!("in memory as made: {} pages", count(data));
        // One byte written in every 16th page.
        for p in (0..LEN / PAGE).step_by(16) {
            // SAFETY: inside the mapping.
            unsafe { data.add(p * PAGE).write(1) };
        }
        eprintln!("after writing every 16th page: {} pages", count(data));
        let fresh = Fresh::new(LEN);
        let zeros = vec![0u8; LEN];
        // SAFETY: the buffer is ours (the pages written above are not noted: compared as they are).
        let skipped = unsafe { copy(data, &fresh, 0, zeros.as_ptr(), LEN) };
        eprintln!("zero copy left out {} of {} pages; in memory now: {} pages", skipped / PAGE, LEN / PAGE, count(data));
        assert_eq!(held(data, LEN), zeros);
    }

    /// What the PC's memory pays for write-back system-memory buffers as the
    /// driver makes them, measured outside the working set too: the system's
    /// available physical memory (`GlobalMemoryStatusEx`), the process's
    /// working set and private commit, and `QueryWorkingSetEx` over the
    /// buffers, before and after making 32 buffers of 16 MiB
    /// (`Host::shared_buffer_own`, the census's 1-16 MB private blocks) and
    /// 4 heaps of 64 MiB like the buffer pool's shared blocks (the 16-256 MB
    /// class), then after writing one byte in every 16th page. If "available"
    /// drops by about the bytes made while nothing was written, the driver
    /// pays for every page at creation and leaving zero pages unwritten saves
    /// nothing for these owners. Prints; asserts nothing about the driver.
    #[test]
    #[ignore = "needs a D3D12 device; prints the physical cost of fresh write-back buffers"]
    fn d3d12_write_back_buffers_physical_cost() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const LEN: usize = 16 << 20;
        const BUFFERS: usize = 32;
        const HEAP: u64 = 64 << 20;
        const HEAPS: usize = 4;
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device");
            return;
        };
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        let state = || {
            // SAFETY: plain queries into zeroed structures of the right size.
            let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
            m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
            unsafe { GlobalMemoryStatusEx(&mut m) };
            let mut c: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
            c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
            (m.ullAvailPhys, c.WorkingSetSize as u64, c.PagefileUsage as u64)
        };
        let say = |what: &str, was: (u64, u64, u64), now: (u64, u64, u64), resident: usize| {
            eprintln!(
                "{what}: available physical {:+.0} MiB, working set {:+.0} MiB, private commit {:+.0} MiB; pages in the working set (QueryWorkingSetEx over them): {} ({:.0} MiB)",
                mib(now.0) - mib(was.0),
                mib(now.1) - mib(was.1),
                mib(now.2) - mib(was.2),
                resident,
                mib((resident * PAGE) as u64)
            );
        };
        let start = state();
        let buffers: Vec<_> = (0..BUFFERS).map(|_| host.shared_buffer_own(LEN as u64).expect("a write-back buffer")).collect();
        let resident = |bs: &[(ID3D12Resource, *mut u8)]| bs.iter().map(|(_, d)| in_memory(*d, LEN).iter().filter(|t| **t).count()).sum::<usize>();
        let made = state();
        say(&format!("{BUFFERS} write-back buffers of 16 MiB made ({} MiB)", BUFFERS * 16), start, made, resident(&buffers));
        // Heaps like the pool's shared blocks, each with one placed buffer mapped.
        let properties = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut heaps = Vec::new();
        for _ in 0..HEAPS {
            let desc = D3D12_HEAP_DESC { SizeInBytes: HEAP, Properties: properties, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS };
            let mut heap: Option<ID3D12Heap> = None;
            // SAFETY: plain creation.
            unsafe { host.device.CreateHeap(&desc, &mut heap) }.expect("a heap");
            let heap = heap.expect("a heap");
            let rdesc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: HEAP,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let mut buffer: Option<ID3D12Resource> = None;
            let mut data = std::ptr::null_mut();
            // SAFETY: plain placement and mapping of a CPU-visible buffer.
            unsafe {
                host.device.CreatePlacedResource(&heap, 0, &rdesc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer).expect("a placed buffer");
                buffer.as_ref().expect("a placed buffer").Map(0, None, Some(&mut data)).expect("mapped");
            }
            heaps.push((heap, buffer.expect("a placed buffer"), data.cast::<u8>()));
        }
        let heaps_made = state();
        let heap_resident: usize = heaps.iter().map(|(_, _, d)| in_memory(*d, HEAP as usize).iter().filter(|t| **t).count()).sum();
        say(&format!("{HEAPS} write-back heaps of 64 MiB made ({} MiB)", HEAPS as u64 * 64), made, heaps_made, heap_resident);
        for (_, d) in &buffers {
            for p in (0..LEN / PAGE).step_by(16) {
                // SAFETY: inside the mapping.
                unsafe { d.add(p * PAGE).write(1) };
            }
        }
        let written = state();
        say("one byte written in every 16th page of the 16 MiB buffers", heaps_made, written, resident(&buffers));
        drop(heaps);
        drop(buffers);
        let gone = state();
        say("all let go", written, gone, 0);
    }
}
