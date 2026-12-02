//! Live bytes of our Rust heap by the code that allocated them (`VICTORY_HEAP_SITES=1`; off by
//! default), in release builds.
//!
//! The page census of 2026-12-02 (PID 15688) found six mimalloc arenas holding about 3.6 GiB in
//! memory, our largest owner, and nothing said which code holds it. With the switch, the global
//! allocator (`heapcount::Counted`, mimalloc underneath, unchanged) samples its allocations:
//!
//! - every block of [`RATE`] (256 KiB) or more is recorded, with its own size as its weight;
//! - of the smaller blocks, one sample point falls every [`RATE`] bytes a thread allocates on
//!   average (the gaps drawn evenly from half to one and a half [`RATE`], so a loop of equal
//!   blocks is not sampled in step), and a block that a sample point falls in is recorded with a
//!   weight of [`RATE`] for each point in it: unbiased, the weights' sum estimates the live bytes;
//! - a recorded block keeps the return addresses of the code that asked for it
//!   (`RtlCaptureStackBackTrace`, [`DEPTH`] frames), and the blocks with the same addresses (a
//!   *site*) add up; a release of a recorded block takes its weight off again.
//!
//! Every 10 s a thread of its own says the [`TOP`] sites with the most live bytes (estimated), with
//! their live sampled blocks, the largest of them, and their frames as `module+0xoffset`, beside
//! mimalloc's own committed and reserved bytes; target `victory_gpu::heap_sites`.
//! `scripts/heap-sites-symbolize.py` turns the frames into function, file and line with the
//! build's PDB, offline.
//!
//! Cost: off, one relaxed load and a branch per allocation and release. On, an allocation also
//! counts down a per-thread number; a release of any block looks at one 16-bit counter of a
//! table hashed by address (nonzero only if a recorded block may be there) and takes a lock only
//! then; a sample takes the stack (a few microseconds) and the lock. No memory of the global
//! allocator is used for the tables (they are one `VirtualAlloc` region of about 15 MB, made
//! when the switch is first seen on), so recording never calls back into itself.
//!
//! The switch is read from the process environment at the first allocation (export it before
//! starting `victory.exe`: everything is seen), and once more when the host is made
//! ([`start`]; `--set VICTORY_HEAP_SITES=1` is put into the environment after the first
//! allocations, so blocks made before then are not seen). Turning it on late is safe: releases of
//! blocks never recorded are not found and change nothing.

use std::cell::Cell;
use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU8, AtomicU16, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

/// One sample per this many bytes allocated, on average; blocks this large and larger are all
/// recorded.
pub(crate) const RATE: u64 = 256 << 10;
/// Return addresses kept per sample.
pub(crate) const DEPTH: usize = 16;
/// Sites (distinct stacks) kept; slot 0 holds samples that found no room.
const SITES: usize = 1 << 14;
/// Recorded blocks alive at once.
const OBJECTS: usize = 1 << 18;
/// Counters of the release filter.
const FILTER: usize = 1 << 21;
/// Sites named in each report.
pub(crate) const TOP: usize = 40;
/// Seconds between reports.
const EVERY_S: u64 = 10;

/// A site: blocks recorded with the same return addresses.
#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Site {
    /// The stack's hash; 0: an empty slot, 1: the slot of samples that found no room.
    pub(crate) key: u64,
    pub(crate) frames: [usize; DEPTH],
    pub(crate) depth: u32,
    /// Estimated live bytes: the sum of the live samples' weights.
    pub(crate) bytes: u64,
    /// Live recorded blocks.
    pub(crate) count: u64,
    /// Bytes the live recorded blocks asked for.
    pub(crate) asked: u64,
    /// Samples taken here since the start.
    pub(crate) ever: u64,
    /// The largest live recorded block (filled at the report).
    pub(crate) biggest: u64,
}

impl Site {
    pub(crate) const EMPTY: Site =
        Site { key: 0, frames: [0; DEPTH], depth: 0, bytes: 0, count: 0, asked: 0, ever: 0, biggest: 0 };
}

/// A recorded block.
#[derive(Clone, Copy)]
#[repr(C)]
struct Object {
    /// Its address; 0: an empty slot.
    at: usize,
    site: u32,
    size: u64,
    weight: u64,
}

impl Object {
    const EMPTY: Object = Object { at: 0, site: 0, size: 0, weight: 0 };
}

/// The tables behind the lock. All zero is their empty state (the region comes zeroed).
#[repr(C)]
struct Book {
    sites: [Site; SITES],
    objects: [Object; OBJECTS],
    /// Sites in use.
    used: u64,
    /// Recorded blocks alive.
    live: u64,
    /// Their weights' sum.
    total: u64,
    /// Samples not recorded: the block table was three quarters full.
    dropped: u64,
    /// Recorded blocks found already in the table at their address when made again (a release
    /// not seen; replaced).
    replaced: u64,
}

/// Splits the bits of `x` over all 64 (murmur3's finaliser).
fn mix(x: u64) -> u64 {
    let x = (x ^ (x >> 33)).wrapping_mul(0xff51_afd7_ed55_8ccd);
    let x = (x ^ (x >> 33)).wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

/// The release filter's counter for a block at `at`.
fn filter_slot(at: usize) -> usize {
    mix(at as u64) as usize & (FILTER - 1)
}

/// Where a block at `at` is first looked for in the block table (other bits than the filter's).
fn object_home(at: usize) -> usize {
    (mix(at as u64) >> 40) as usize & (OBJECTS - 1)
}

/// A stack's hash: never 0 (empty) or 1 (no room).
pub(crate) fn stack_key(frames: &[usize]) -> u64 {
    let mut h = 0x9e37_79b9_7f4a_7c15u64 ^ frames.len() as u64;
    for &f in frames {
        h = mix(h ^ f as u64);
    }
    h.max(2)
}

impl Book {
    /// The slot of the site with `key`, made if new; slot 0 when there is no room near.
    fn site_of(&mut self, key: u64, frames: &[usize; DEPTH], depth: usize) -> usize {
        let mut i = 1 + (key % (SITES as u64 - 1)) as usize;
        // A site with no live blocks in the window, taken over if no empty slot is found (a
        // long run makes more stacks than there are slots).
        let mut dead = None;
        for _ in 0..64 {
            let s = &mut self.sites[i];
            if s.key == key {
                return i;
            }
            if s.key == 0 {
                s.key = key;
                s.frames = *frames;
                s.depth = depth as u32;
                self.used += 1;
                return i;
            }
            if dead.is_none() && s.count == 0 {
                dead = Some(i);
            }
            i = if i + 1 == SITES { 1 } else { i + 1 };
        }
        if let Some(i) = dead {
            self.sites[i] = Site { key, frames: *frames, depth: depth as u32, ..Site::EMPTY };
            return i;
        }
        self.sites[0].key = 1;
        0
    }

    fn unweigh(&mut self, o: Object) {
        let s = &mut self.sites[o.site as usize];
        s.bytes = s.bytes.saturating_sub(o.weight);
        s.count = s.count.saturating_sub(1);
        s.asked = s.asked.saturating_sub(o.size);
        self.total = self.total.saturating_sub(o.weight);
    }

    /// Records a block at `at` of `size` bytes with `weight` at the site of `frames[..depth]`.
    fn add(&mut self, filter: &[AtomicU16], at: usize, size: u64, weight: u64, frames: &[usize; DEPTH], depth: usize) {
        if self.live as usize * 4 >= OBJECTS * 3 {
            self.dropped += 1;
            return;
        }
        let site = self.site_of(stack_key(&frames[..depth]), frames, depth);
        let mut i = object_home(at);
        let mut replaced = false;
        loop {
            let o = self.objects[i];
            if o.at == 0 {
                break;
            }
            if o.at == at {
                self.unweigh(o);
                self.replaced += 1;
                replaced = true;
                break;
            }
            i = (i + 1) & (OBJECTS - 1);
        }
        self.objects[i] = Object { at, site: site as u32, size, weight };
        if !replaced {
            self.live += 1;
            filter[filter_slot(at)].fetch_add(1, Relaxed);
        }
        let s = &mut self.sites[site];
        s.bytes += weight;
        s.count += 1;
        s.asked += size;
        s.ever += 1;
        self.total += weight;
    }

    /// The slot of the recorded block at `at`, if there is one.
    fn find(&self, at: usize) -> Option<usize> {
        let mut i = object_home(at);
        loop {
            let o = &self.objects[i];
            if o.at == 0 {
                return None;
            }
            if o.at == at {
                return Some(i);
            }
            i = (i + 1) & (OBJECTS - 1);
        }
    }

    /// Takes the recorded block at `at` off, if there is one (linear probing, entries after it
    /// shifted back so no gap breaks a later search).
    fn remove(&mut self, filter: &[AtomicU16], at: usize) -> bool {
        let Some(i) = self.find(at) else {
            return false;
        };
        let o = self.objects[i];
        self.unweigh(o);
        self.live = self.live.saturating_sub(1);
        filter[filter_slot(at)].fetch_sub(1, Relaxed);
        let mut hole = i;
        let mut j = (i + 1) & (OBJECTS - 1);
        loop {
            let o = self.objects[j];
            if o.at == 0 {
                break;
            }
            // `o` may fill the hole if the hole lies between its home and `j` (cyclically).
            let from_home = j.wrapping_sub(object_home(o.at)) & (OBJECTS - 1);
            let from_hole = j.wrapping_sub(hole) & (OBJECTS - 1);
            if from_home >= from_hole {
                self.objects[hole] = o;
                hole = j;
            }
            j = (j + 1) & (OBJECTS - 1);
        }
        self.objects[hole] = Object::EMPTY;
        true
    }

    /// The [`TOP`] sites with the most live bytes, most first, with their largest live block
    /// filled in; and how many there are (up to [`TOP`]).
    fn top(&mut self) -> ([Site; TOP], usize) {
        for s in self.sites.iter_mut() {
            s.biggest = 0;
        }
        for o in self.objects.iter() {
            if o.at != 0 {
                let s = &mut self.sites[o.site as usize];
                s.biggest = s.biggest.max(o.size);
            }
        }
        let mut top = [Site::EMPTY; TOP];
        let mut n = 0usize;
        for s in self.sites.iter() {
            if s.key == 0 || s.bytes == 0 {
                continue;
            }
            let mut k = if n < TOP {
                n += 1;
                n - 1
            } else if s.bytes > top[TOP - 1].bytes {
                TOP - 1
            } else {
                continue;
            };
            top[k] = *s;
            while k > 0 && top[k].bytes > top[k - 1].bytes {
                top.swap(k, k - 1);
                k -= 1;
            }
        }
        (top, n)
    }
}

/// 0: the switch is not read yet, 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);
/// Whether it was on from the first allocation.
static FROM_FIRST: AtomicBool = AtomicBool::new(false);
static BOOK: AtomicPtr<Book> = AtomicPtr::new(std::ptr::null_mut());
static FILTER_AT: AtomicPtr<AtomicU16> = AtomicPtr::new(std::ptr::null_mut());
/// The lock over [`BOOK`] (a spin lock: the global allocator cannot use one that allocates).
static LOCK: AtomicBool = AtomicBool::new(false);
/// Samples taken (relaxed; for the report).
static SAMPLES: AtomicU64 = AtomicU64::new(0);

/// [`LOCK`] held.
struct Held;

fn lock() -> Held {
    let mut spins = 0u32;
    while LOCK.compare_exchange_weak(false, true, Acquire, Relaxed).is_err() {
        spins += 1;
        if spins < 64 {
            std::hint::spin_loop();
        } else {
            // `SwitchToThread`: allocates nothing.
            std::thread::yield_now();
        }
    }
    Held
}

impl Drop for Held {
    fn drop(&mut self) {
        LOCK.store(false, Release);
    }
}

/// The tables, while the lock is held. Only called once they are made.
fn book(_held: &mut Held) -> &mut Book {
    // SAFETY: set once before `STATE` turns on and never freed; only reached under the lock, which
    // `_held` proves, so no other reference to it lives.
    unsafe { &mut *BOOK.load(Acquire) }
}

/// The release filter, once made.
fn filter() -> Option<&'static [AtomicU16]> {
    let at = FILTER_AT.load(Acquire);
    // SAFETY: set once to a zeroed, committed region of `FILTER` counters, never freed.
    (!at.is_null()).then(|| unsafe { std::slice::from_raw_parts(at, FILTER) })
}

/// `s` as a NUL-terminated wide string, at compile time.
const fn wide<const N: usize>(s: &str) -> [u16; N] {
    let b = s.as_bytes();
    assert!(b.len() < N, "room for the NUL");
    let mut out = [0u16; N];
    let mut i = 0;
    while i < b.len() {
        out[i] = b[i] as u16;
        i += 1;
    }
    out
}

const NAME: [u16; 19] = wide("VICTORY_HEAP_SITES");

/// Whether `VICTORY_HEAP_SITES=1` is in the process environment; allocates nothing.
fn switch_set() -> bool {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut value = [0u16; 8];
    // SAFETY: a NUL-terminated name and a buffer of the length given.
    let n = unsafe { GetEnvironmentVariableW(NAME.as_ptr(), value.as_mut_ptr(), value.len() as u32) } as usize;
    n < value.len() && crate::heapcount::value_on(&value[..n])
}

/// Makes the tables if they are not made yet and turns recording on; false if the memory for them
/// was refused (then it stays off). Allocates nothing of the global allocator's.
fn turn_on() -> bool {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    /// Highest addresses first: far from the console addresses below 1 TiB.
    const MEM_TOP_DOWN: u32 = 0x0010_0000;
    let _held = lock();
    if BOOK.load(Acquire).is_null() {
        let bytes = size_of::<Book>() + FILTER * size_of::<AtomicU16>();
        // SAFETY: a fresh region of our own; zeroed by the system, which is the tables' empty
        // state.
        let at = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT | MEM_TOP_DOWN, PAGE_READWRITE) };
        if at.is_null() {
            let _ = STATE.compare_exchange(0, 1, Relaxed, Relaxed);
            return false;
        }
        // `Book` is a multiple of 8 bytes long: the counters after it are aligned.
        FILTER_AT.store(at.cast::<u8>().wrapping_add(size_of::<Book>()).cast(), Release);
        BOOK.store(at.cast(), Release);
    }
    STATE.store(2, Release);
    true
}

#[cold]
fn read_switch() -> bool {
    if switch_set() {
        let on = turn_on();
        FROM_FIRST.store(on, Relaxed);
        return on;
    }
    let _ = STATE.compare_exchange(0, 1, Relaxed, Relaxed);
    STATE.load(Relaxed) == 2
}

/// Whether allocations are recorded (the allocator asks: allocates nothing).
#[inline]
pub(crate) fn on() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => read_switch(),
    }
}

/// The next gap between sample points: evenly from `RATE / 2` to `3 * RATE / 2`; `seed` is a
/// xorshift state, never 0.
fn gap(seed: &mut u64) -> i64 {
    let mut x = *seed;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *seed = x;
    (RATE / 2 + (x.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) % RATE) as i64
}

/// The weight a block of `size` bytes is recorded with, 0 if it is not a sample. `left` is the
/// thread's bytes left to the next sample point; the points stay at their place in the thread's
/// stream of bytes, so a block that several fall in counts each.
pub(crate) fn weigh(left: &mut i64, seed: &mut u64, size: u64) -> u64 {
    if size >= RATE {
        return size;
    }
    let mut l = *left - size as i64;
    let mut n = 0u64;
    while l <= 0 {
        l += gap(seed);
        n += 1;
    }
    *left = l;
    n * RATE
}

thread_local! {
    /// Bytes left to this thread's next sample point, and its gap generator's state (0: not
    /// started).
    static COUNTDOWN: Cell<(i64, u64)> = const { Cell::new((0, 0)) };
}

/// The weight of a block of `size` bytes this thread made, 0 if it is not a sample.
#[inline]
fn sample_weight(size: usize) -> u64 {
    if size as u64 >= RATE {
        return size as u64;
    }
    COUNTDOWN
        .try_with(|c| {
            let (mut left, mut seed) = c.get();
            if seed == 0 {
                // Different per thread: the cell's own address, and a count.
                static THREADS: AtomicU64 = AtomicU64::new(0);
                seed = mix(c as *const _ as u64 ^ THREADS.fetch_add(1, Relaxed).wrapping_mul(0x9e37_79b9)) | 1;
                left = gap(&mut seed);
            }
            let w = weigh(&mut left, &mut seed, size as u64);
            c.set((left, seed));
            w
        })
        .unwrap_or(0)
}

/// A block of `size` bytes was made at `at` (with recording on).
#[inline]
pub(crate) fn made(at: *mut u8, size: usize) {
    let weight = sample_weight(size);
    if weight != 0 {
        record(at as usize, size as u64, weight);
    }
}

#[cold]
#[inline(never)]
fn record(at: usize, size: u64, weight: u64) {
    use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
    let Some(filter) = filter() else {
        return;
    };
    let mut raw = [std::ptr::null_mut(); DEPTH];
    // SAFETY: room for `DEPTH` addresses; the hash is not asked for. Frame 0 (this function) is
    // skipped.
    let depth = unsafe { RtlCaptureStackBackTrace(1, DEPTH as u32, raw.as_mut_ptr(), std::ptr::null_mut()) } as usize;
    let frames = raw.map(|f| f as usize);
    SAMPLES.fetch_add(1, Relaxed);
    let mut held = lock();
    book(&mut held).add(filter, at, size, weight, &frames, depth.min(DEPTH));
}

/// A block at `at` is about to be released (with recording on): taken off if recorded. Called
/// before the allocator has it back, so its address cannot be given out and recorded again
/// meanwhile.
#[inline]
pub(crate) fn released(at: *mut u8) {
    if let Some(filter) = filter()
        && filter[filter_slot(at as usize)].load(Relaxed) != 0
    {
        forget(filter, at as usize);
    }
}

#[cold]
#[inline(never)]
fn forget(filter: &[AtomicU16], at: usize) {
    let mut held = lock();
    book(&mut held).remove(filter, at);
}

/// What one report says, gathered under the lock.
pub(crate) struct Report {
    pub(crate) top: [Site; TOP],
    pub(crate) n: usize,
    pub(crate) total: u64,
    pub(crate) live: u64,
    pub(crate) used: u64,
    pub(crate) dropped: u64,
    pub(crate) replaced: u64,
    pub(crate) no_room: u64,
}

/// The sites' state now, if recording is on. Allocates nothing under the lock.
pub(crate) fn gather() -> Option<Report> {
    if STATE.load(Acquire) != 2 {
        return None;
    }
    let mut held = lock();
    let b = book(&mut held);
    let (top, n) = b.top();
    Some(Report {
        top,
        n,
        total: b.total,
        live: b.live,
        used: b.used,
        dropped: b.dropped,
        replaced: b.replaced,
        no_room: b.sites[0].bytes,
    })
}

/// The module holding `at` (its base) and its file name, if any.
pub(crate) fn module_of(at: usize) -> Option<(usize, String)> {
    use windows_sys::Win32::System::LibraryLoader::{
        GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT, GetModuleFileNameW,
        GetModuleHandleExW,
    };
    let mut module = std::ptr::null_mut();
    // SAFETY: an address asked about, not read; the handle is not counted (nothing to free).
    let ok = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            at as *const u16,
            &mut module,
        )
    };
    if ok == 0 || module.is_null() {
        return None;
    }
    let mut name = [0u16; 520];
    // SAFETY: a module handle just given and a buffer of the length given.
    let n = unsafe { GetModuleFileNameW(module, name.as_mut_ptr(), name.len() as u32) } as usize;
    let path = String::from_utf16_lossy(&name[..n.min(name.len())]);
    let file = path.rsplit(['\\', '/']).next().unwrap_or(&path).to_owned();
    Some((module as usize, file))
}

/// `frames` as `module+0xoffset` words (a bare address where no module holds it).
pub(crate) fn frames_text(frames: &[usize]) -> String {
    let words: Vec<String> = frames
        .iter()
        .map(|&f| match module_of(f) {
            Some((base, file)) => format!("{file}+{:#x}", f - base),
            None => format!("{f:#x}"),
        })
        .collect();
    words.join(" ")
}

/// Starts the reports (at the host's making): reads the switch again (a `--set` puts it into the
/// environment after the first allocations) and, if it is on, starts the reporting thread once.
pub(crate) fn start() {
    if cfg!(feature = "diagnostics") {
        // Diagnostics builds put `copystat`'s allocator in front: nothing would be recorded.
        return;
    }
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !on() && std::env::var_os("VICTORY_HEAP_SITES").is_some_and(|v| v == "1") {
        turn_on();
    }
    if STATE.load(Acquire) != 2 || STARTED.swap(true, Relaxed) {
        return;
    }
    tracing::warn!(
        rate_kib = RATE >> 10,
        depth = DEPTH,
        from_first_allocation = FROM_FIRST.load(Relaxed),
        "heap sites on (VICTORY_HEAP_SITES=1): our Rust heap's allocations are sampled by the code that made them; \
         every {EVERY_S} s the {TOP} sites holding the most are said at target victory_gpu::heap_sites (info)"
    );
    let started = std::thread::Builder::new().name("victory-heap-sites".into()).spawn(|| {
        let mut n = 0u64;
        loop {
            std::thread::sleep(std::time::Duration::from_secs(EVERY_S));
            n += 1;
            log(n);
        }
    });
    if let Err(e) = started {
        tracing::warn!("heap sites: the reporting thread did not start: {e}");
    }
}

pub(crate) fn log(n: u64) {
    let Some(r) = gather() else {
        return;
    };
    let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
    let mi = crate::mipurge::stats().unwrap_or_default();
    // With `VICTORY_HEAP_COUNT=1` too: the exact live bytes, to check the estimate against.
    let exact = crate::heapcount::live().map_or_else(String::new, |l| {
        let bytes = l[..crate::heapcount::CLASSES].iter().fold(0u64, |s, &v| s.wrapping_add(v));
        format!("; exact live bytes (VICTORY_HEAP_COUNT) {:.1} MB", mb(bytes))
    });
    tracing::info!(
        target: "victory_gpu::heap_sites",
        n,
        "heap sites: {:.1} MB live by the samples (estimated) in {} recorded blocks at {} sites; mimalloc committed {:.1} MB, \
         reserved {:.1} MB (committed beyond the estimate {:.1} MB); samples taken {}, not recorded for want of room {}, \
         found again unreleased {}, at the no-room site {:.1} MB; 1 sample per {} KiB allocated, all blocks of {} KiB and more{exact}",
        mb(r.total),
        r.live,
        r.used,
        mb(mi.committed),
        mb(mi.reserved),
        mb(mi.committed.saturating_sub(r.total)),
        SAMPLES.load(Relaxed),
        r.dropped,
        r.replaced,
        mb(r.no_room),
        RATE >> 10,
        RATE >> 10,
    );
    for (rank, s) in r.top[..r.n].iter().enumerate() {
        tracing::info!(
            target: "victory_gpu::heap_sites",
            n,
            rank = rank + 1,
            "heap site {}: {:.1} MB live (estimated), {} recorded blocks live asking {:.1} MB, biggest {} KB, {} samples \
             ever; stack {:016x}: {}",
            rank + 1,
            mb(s.bytes),
            s.count,
            mb(s.asked),
            s.biggest >> 10,
            s.ever,
            s.key,
            frames_text(&s.frames[..s.depth as usize]),
        );
    }
}

/// Test support: the site of the recorded block at `at` (its key and estimated live bytes), if
/// `at` is recorded.
#[cfg(test)]
pub(crate) fn site_at(at: *const u8) -> Option<(u64, u64)> {
    if STATE.load(Acquire) != 2 {
        return None;
    }
    let mut held = lock();
    let b = book(&mut held);
    let i = b.find(at as usize)?;
    let s = b.sites[b.objects[i].site as usize];
    Some((s.key, s.bytes))
}

/// Test support: the estimated live bytes and live recorded blocks of the site with `key`.
#[cfg(test)]
pub(crate) fn site_bytes(key: u64) -> Option<(u64, u64)> {
    if STATE.load(Acquire) != 2 {
        return None;
    }
    let mut held = lock();
    let b = book(&mut held);
    b.sites.iter().find(|s| s.key == key).map(|s| (s.bytes, s.count))
}

/// Test support: recording on in this process, as the switch would.
#[cfg(test)]
pub(crate) fn turn_on_for_test() -> bool {
    turn_on()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn large_blocks_weigh_their_size_and_small_ones_add_up_to_theirs() {
        let (mut left, mut seed) = (RATE as i64, 12345u64);
        assert_eq!(weigh(&mut left, &mut seed, RATE), RATE);
        assert_eq!(weigh(&mut left, &mut seed, 64 << 20), 64 << 20);
        assert_eq!(left, RATE as i64, "large blocks leave the countdown alone");
        for size in [16u64, 100, 4096, 40 << 10, 200 << 10] {
            let total = 256u64 << 20;
            let mut weights = 0u64;
            for _ in 0..total / size {
                weights += weigh(&mut left, &mut seed, size);
            }
            let made = total / size * size;
            let err = (weights as f64 - made as f64).abs() / made as f64;
            assert!(err < 0.03, "{size} B blocks: {weights} weighed for {made} made");
        }
    }

    #[test]
    fn gaps_stay_between_a_half_and_one_and_a_half_rates() {
        let mut seed = 99u64;
        let mut sum = 0i64;
        for _ in 0..100_000 {
            let g = gap(&mut seed);
            assert!((RATE as i64 / 2..3 * RATE as i64 / 2).contains(&g), "{g}");
            sum += g;
        }
        let mean = sum as f64 / 100_000.0;
        assert!((mean / RATE as f64 - 1.0).abs() < 0.01, "{mean}");
    }

    /// The block table finds every block recorded and not removed, after removals that shift
    /// entries back, and keeps the sites' sums.
    #[test]
    fn the_block_table_keeps_what_is_recorded() {
        // SAFETY: a zeroed `Book` is its empty state (as `turn_on` makes it); too large for the stack.
        let mut book: Box<Book> = unsafe {
            let p = std::alloc::alloc_zeroed(std::alloc::Layout::new::<Book>()).cast::<Book>();
            assert!(!p.is_null());
            Box::from_raw(p)
        };
        let filter: Vec<AtomicU16> = (0..FILTER).map(|_| AtomicU16::new(0)).collect();
        let frames_a = [0x1000usize; DEPTH];
        let mut frames_b = [0x2000usize; DEPTH];
        frames_b[3] = 0x2004;
        let addresses: Vec<usize> = (1..=60_000usize).map(|i| i * 48 + 0x10_0000).collect();
        for (k, &at) in addresses.iter().enumerate() {
            let frames = if k.is_multiple_of(3) { &frames_b } else { &frames_a };
            book.add(&filter, at, 48, RATE, frames, 8);
        }
        assert_eq!(book.live, 60_000);
        assert_eq!(book.used, 2);
        for &at in addresses.iter().step_by(2) {
            assert!(book.remove(&filter, at));
            assert!(!book.remove(&filter, at), "removed once");
        }
        for (k, &at) in addresses.iter().enumerate() {
            assert_eq!(book.find(at).is_some(), !k.is_multiple_of(2), "{at:#x}");
            assert!(filter[filter_slot(at)].load(Relaxed) != 0 || k.is_multiple_of(2));
        }
        assert_eq!(book.live, 30_000);
        assert_eq!(book.total, 30_000 * RATE);
        let a = *book.sites.iter().find(|s| s.key == stack_key(&frames_a[..8])).unwrap();
        let b = *book.sites.iter().find(|s| s.key == stack_key(&frames_b[..8])).unwrap();
        assert_eq!(a.count + b.count, 30_000);
        // k odd and k % 3 == 0: k = 3, 9, 15, ... below 60,000.
        assert_eq!(b.count, 10_000);
        let (top, n) = book.top();
        assert_eq!(n, 2);
        assert_eq!(top[0].key, a.key);
        assert_eq!(top[0].biggest, 48);
        for &at in addresses.iter().skip(1).step_by(2) {
            assert!(book.remove(&filter, at));
        }
        assert_eq!(book.live, 0);
        assert_eq!(book.total, 0);
        assert!(filter.iter().all(|c| c.load(Relaxed) == 0));
        assert!(book.objects.iter().all(|o| o.at == 0));
    }

    #[test]
    fn a_block_made_again_unreleased_replaces_its_record() {
        // SAFETY: as above.
        let mut book: Box<Book> = unsafe { Box::from_raw(std::alloc::alloc_zeroed(std::alloc::Layout::new::<Book>()).cast()) };
        let filter: Vec<AtomicU16> = (0..FILTER).map(|_| AtomicU16::new(0)).collect();
        let f = [7usize; DEPTH];
        book.add(&filter, 0x5000, 100, RATE, &f, 4);
        book.add(&filter, 0x5000, 1 << 20, 1 << 20, &f, 4);
        assert_eq!((book.live, book.replaced, book.total), (1, 1, 1 << 20));
        assert_eq!(filter[filter_slot(0x5000)].load(Relaxed), 1);
        assert!(book.remove(&filter, 0x5000));
        assert_eq!(filter[filter_slot(0x5000)].load(Relaxed), 0);
    }

    #[inline(never)]
    fn plant_4k(n: usize) -> Vec<Vec<u8>> {
        (0..n).map(|_| std::hint::black_box(Vec::<u8>::with_capacity(4096))).collect()
    }

    #[inline(never)]
    fn plant_40k(n: usize) -> Vec<Vec<u8>> {
        (0..n).map(|_| std::hint::black_box(Vec::<u8>::with_capacity(40 << 10))).collect()
    }

    #[inline(never)]
    fn plant_100(n: usize) -> Vec<Box<[u8; 100]>> {
        (0..n).map(|_| std::hint::black_box(Box::new([1u8; 100]))).collect()
    }

    #[inline(never)]
    fn plant_3m(n: usize) -> Vec<Vec<u8>> {
        (0..n).map(|_| std::hint::black_box(Vec::<u8>::with_capacity(3 << 20))).collect()
    }

    #[inline(never)]
    fn plant_zeroed_64m() -> Vec<u8> {
        std::hint::black_box(vec![0u8; 64 << 20])
    }

    /// The site of the planted blocks (any one recorded tells it) and its estimate.
    fn site_of<T>(blocks: &[T], at: impl Fn(&T) -> *const u8) -> (u64, u64) {
        blocks.iter().find_map(|b| site_at(at(b))).expect("some planted block recorded")
    }

    /// Planted allocations of known sizes at five sites, through the real global allocator: each
    /// site's estimate within 10 % of what it holds (blocks of 256 KiB and more: exactly), and
    /// nothing left at a site once its blocks are freed.
    #[cfg(not(feature = "diagnostics"))]
    #[test]
    fn planted_sites_are_measured_within_ten_percent() {
        assert!(turn_on_for_test());
        let a = plant_4k(8192); // 32 MiB in 4 KiB blocks: ~128 samples
        let b = plant_40k(1024); // 40 MiB in 40 KiB blocks
        let c = plant_100(300_000); // 28.6 MiB in 100 B blocks
        let d = plant_3m(12); // 36 MiB in 3 MiB blocks: all recorded
        let e = plant_zeroed_64m(); // one zeroed 64 MiB block
        let sites = [
            ("4 KiB", site_of(&a, |v| v.as_ptr()), (8192u64 * 4096)),
            ("40 KiB", site_of(&b, |v| v.as_ptr()), 1024 * (40 << 10)),
            ("100 B", site_of(&c, |v| &v[0] as *const u8), 300_000 * 100),
            ("3 MiB", site_of(&d, |v| v.as_ptr()), 12 * (3 << 20)),
            ("zeroed 64 MiB", site_at(e.as_ptr()).expect("a large block is always recorded"), 64 << 20),
        ];
        let keys: Vec<u64> = sites.iter().map(|(_, (k, _), _)| *k).collect();
        for (i, k) in keys.iter().enumerate() {
            assert!(!keys[..i].contains(k), "sites told apart: {}", sites[i].0);
        }
        for (name, (_, estimate), planted) in sites {
            let err = (estimate as f64 - planted as f64).abs() / planted as f64;
            eprintln!("heap sites test: {name}: planted {planted} B, estimated {estimate} B, {:.2} % off", err * 100.0);
            assert!(err <= 0.10, "{name}: planted {planted} B, estimated {estimate} B");
        }
        assert_eq!(sites[3].1.1, 12 * (3 << 20), "large blocks exactly");
        assert_eq!(sites[4].1.1, 64 << 20, "large blocks exactly");
        drop((a, b, c, d, e));
        for (k, name) in keys.iter().zip(["4 KiB", "40 KiB", "100 B", "3 MiB", "zeroed 64 MiB"]) {
            assert_eq!(site_bytes(*k), Some((0, 0)), "{name}: nothing left once freed");
        }
        // A report gathers without allocating under the lock and names frames.
        let r = gather().expect("on");
        assert!(r.used >= 5);
        let words = frames_text(&[plant_4k as *const () as usize + 1]);
        assert!(words.contains('+'), "{words}");
    }
}
