//! What holds the process's memory, said in the log every five seconds, in
//! every build.
//!
//! `copystat`'s memory lines (diagnostics builds) sort the process's memory
//! by what the layer's own counters say. This looks at the address space
//! itself (a walk with `VirtualQuery`) and splits the committed pages by
//! what they are:
//!
//! - private pages and pages of sections at console addresses (below 1 TiB:
//!   the title's own heaps and its page views, as `copystat`'s memory map
//!   takes them);
//! - private and mapped pages at host addresses (the layer's heap, thread
//!   stacks, the card's driver, our mapped files, DirectStorage's views);
//! - images (the title's executable, its libraries, the system's).
//!
//! Beside them the counters of what the layer holds in its own memory that
//! need no lock to read (translated shaders, shader containers, the pipeline
//! library's file, host copies of title memory, texture staging, upload
//! buffers held by lists, `XMemAlloc` blocks), which only the code that makes
//! them can say.
//!
//! The line is `process memory:`. What the system counts as private and the
//! census does not find at console addresses or in our counters is "unnamed"
//! there; the process heaps' retained free blocks can be asked for with
//! `VICTORY_PROCESS_HEAPS=1` (it walks the process heaps, which takes their
//! locks: off by default). The walk runs on a thread of its own, so a slow
//! one holds up no frame; the line is off by default (its walk of the
//! address space costs frame time) and `VICTORY_PROCESS_MEMORY=1` turns it on.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Console addresses lie below this; everything the host allocates, above.
const HOST: usize = 1 << 40;
/// The regions at host addresses named in the line, largest first.
const BIGGEST: usize = 4;

/// Blocks of the title's general allocator that are alive (`XMemAlloc`
/// without a hook of the title's own: the layer's heap), and their bytes.
static HEAP_BLOCKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Physical-memory sections made (`XMemAllocatePhysicalPages`), and the
/// bytes they reserve; their committed part is in the census.
static SECTIONS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// An `XMemAlloc` block of `size` bytes was made (`made`) or freed.
pub fn heap_block(size: usize, made: bool) {
    if made {
        HEAP_BLOCKS[0].fetch_add(1, Relaxed);
        HEAP_BLOCKS[1].fetch_add(size as u64, Relaxed);
    } else {
        HEAP_BLOCKS[0].fetch_sub(1, Relaxed);
        HEAP_BLOCKS[1].fetch_sub(size as u64, Relaxed);
    }
}

/// The title's audio memory given out of our Rust heap and alive: blocks, bytes. `victory_hle`
/// serves `ApuAlloc` blocks and the audio decoders' working memory (`XApuConnect`) with
/// `alloc_zeroed`, i.e. from mimalloc's arenas at host addresses: title bytes that a census taking
/// console addresses for the title's sees as the layer's.
static AUDIO_BLOCKS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A block of the title's audio memory of `size` bytes was taken from our heap (`made`) or given
/// back.
pub fn audio_block(size: usize, made: bool) {
    if made {
        AUDIO_BLOCKS[0].fetch_add(1, Relaxed);
        AUDIO_BLOCKS[1].fetch_add(size as u64, Relaxed);
    } else {
        AUDIO_BLOCKS[0].fetch_sub(1, Relaxed);
        AUDIO_BLOCKS[1].fetch_sub(size as u64, Relaxed);
    }
}

/// A section of physical pages of `bytes` bytes was made.
pub fn section_made(bytes: u64) {
    SECTIONS[0].fetch_add(1, Relaxed);
    SECTIONS[1].fetch_add(bytes, Relaxed);
}

/// Of the host copies of title memory (`title` bytes, [`crate::shadow::live_copies`]), the bytes
/// in the process's private commit. The counter is of title bytes covered, not of where the
/// copies' storage is ([`crate::shadow::copy_places`]):
/// - a CPU mirror in a temporary file view (`mirror_file`) is mapped file pages, not commit, and
///   a two-sided copy whose card side is in the card's own memory holds nothing else of the PC's;
/// - a copy with one side holds its bytes once, in system memory (commit);
/// - a second side in system memory (`second`: `VICTORY_CARD_ALL`'s refused copies,
///   `VICTORY_WINDOWS_OWN`'s windows) and a ray-tracing arena's side spilled to system memory
///   (`spilled`) hold them once more, beside the copy's CPU side;
/// - a two-sided copy with no CPU mirror yet (`lazy`: `VICTORY_MIRROR_LAZY`, the `CardCpu::Lazy`
///   bytes of [`crate::shadow::LAZY_CPU`]) holds nothing of the PC's beyond its card side, which is
///   in the card's memory or a sparse side already in `second`. Before this term the line charged
///   those bytes to private commit: the lazy arms of 2026-12-01 showed 6.3 GB "private commit" of
///   copies while the process's private bytes were the same as without lazy.
///
/// Mirrors' 64 KiB rounding against the copies' exact lengths can leave the first term short by
/// the rounding; card memory the CPU maps (windows and buffers in BAR memory) counts as commit
/// here though it is the card's (none on a host without it).
pub(crate) fn copies_in_commit(title: u64, mirror_file: u64, lazy: u64, second: u64, spilled: u64) -> u64 {
    title.saturating_sub(mirror_file.saturating_add(lazy)) + second + spilled
}

/// What a committed region of the address space is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Private,
    Mapped,
    Image,
}

/// A committed region.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Region {
    pub(crate) base: usize,
    pub(crate) size: u64,
    pub(crate) kind: Kind,
}

/// The committed bytes of the address space by owner.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Census {
    pub(crate) regions: u64,
    /// Private pages at console addresses, and at host addresses.
    pub(crate) private: [u64; 2],
    /// Pages of sections (or files) at console addresses, and at host ones.
    pub(crate) mapped: [u64; 2],
    pub(crate) image: u64,
    /// The largest regions at host addresses: address, bytes, kind.
    pub(crate) biggest: Vec<(usize, u64, Kind)>,
}

/// Sorts committed `regions` by owner; `in_title` says whether an address
/// is the title's (a console address).
pub(crate) fn tally(regions: impl IntoIterator<Item = Region>, in_title: impl Fn(usize) -> bool) -> Census {
    let mut c = Census::default();
    for r in regions {
        c.regions += 1;
        let title = r.kind != Kind::Image && in_title(r.base);
        match (r.kind, title) {
            (Kind::Private, true) => c.private[0] += r.size,
            (Kind::Private, false) => c.private[1] += r.size,
            (Kind::Mapped, true) => c.mapped[0] += r.size,
            (Kind::Mapped, false) => c.mapped[1] += r.size,
            (Kind::Image, _) => c.image += r.size,
        }
        if !title && r.kind != Kind::Image {
            let at = c.biggest.partition_point(|&(_, b, _)| b >= r.size);
            if at < BIGGEST {
                c.biggest.insert(at, (r.base, r.size, r.kind));
                c.biggest.truncate(BIGGEST);
            }
        }
    }
    c
}

/// The smallest and largest reservation taken for one of mimalloc's arenas: it reserves 1 GiB at
/// a time (`arena_reserve`, the first eight arenas), and the census found six of exactly 1,024 MB.
const ARENA: std::ops::RangeInclusive<u64> = (1 << 30)..=((1 << 30) + (64 << 20));

/// Private reservations at host addresses of an arena's size ([`ARENA`]): how many, and what of
/// them is committed. This is the shape of mimalloc's arenas: ours, and not only ours. The card
/// driver links mimalloc too: in the core dump of 2026-11-29 (PID 37728) all four such
/// reservations were the driver's (`nvwgf2umx.dll` three, 2,567 MB committed; `nvgpucomp64.dll`
/// one, 561 MB), by the module their arena header points into; in run D2 (2026-12-01) about
/// 2.4 GB of the 6.3 GB were not our mimalloc's. `found` keeps each one's base and commit for
/// [`arena_owner`].
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Arenas {
    pub(crate) count: u64,
    pub(crate) committed: u64,
    pub(crate) found: Vec<(usize, u64)>,
}

/// What the walk sees of one region: its reservation (allocation base), bytes, whether committed,
/// whether private.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Piece {
    pub(crate) reservation: usize,
    pub(crate) size: u64,
    pub(crate) committed: bool,
    pub(crate) private: bool,
}

/// [`Arenas`] summed over the walk's regions in address order (free regions left out): the
/// regions of one reservation follow each other, so one is summed at a time.
#[derive(Debug, Default)]
pub(crate) struct ArenaTally {
    /// The reservation being summed: its base, bytes, committed bytes, whether all private.
    open: Option<(usize, u64, u64, bool)>,
    out: Arenas,
}

impl ArenaTally {
    pub(crate) fn push(&mut self, p: Piece, in_title: &impl Fn(usize) -> bool) {
        let committed = if p.committed { p.size } else { 0 };
        if let Some((base, total, held, private)) = &mut self.open
            && *base == p.reservation
        {
            *total += p.size;
            *held += committed;
            *private &= p.private;
            return;
        }
        self.close(in_title);
        self.open = Some((p.reservation, p.size, committed, p.private));
    }

    fn close(&mut self, in_title: &impl Fn(usize) -> bool) {
        if let Some((base, total, held, private)) = self.open.take()
            && private
            && !in_title(base)
            && ARENA.contains(&total)
        {
            self.out.count += 1;
            self.out.committed += held;
            self.out.found.push((base, held));
        }
    }

    pub(crate) fn finish(mut self, in_title: &impl Fn(usize) -> bool) -> Arenas {
        self.close(in_title);
        self.out
    }
}

/// [`ArenaTally`] over `pieces`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn arenas(pieces: impl IntoIterator<Item = Piece>, in_title: impl Fn(usize) -> bool) -> Arenas {
    let mut t = ArenaTally::default();
    for p in pieces {
        t.push(p, &in_title);
    }
    t.finish(&in_title)
}

/// The committed regions of this process, by a walk over the address space.
#[cfg_attr(not(test), allow(dead_code))]
fn committed_regions() -> Vec<Region> {
    walk().0
}

/// The committed regions of this process, by a walk over the address space, and the arenas'
/// shape among its reservations ([`arenas`]).
fn walk() -> (Vec<Region>, Arenas) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_FREE, MEM_IMAGE, MEM_MAPPED, MEM_PRIVATE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let mut out = Vec::new();
    let mut arenas = ArenaTally::default();
    let in_title = |at: usize| at < HOST;
    let mut at = 0usize;
    loop {
        // SAFETY: plain data the call fills in; it reads the address space's
        // bookkeeping, not the memory at `at`.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let read = unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        if read == 0 || info.RegionSize == 0 {
            break;
        }
        if info.State != MEM_FREE {
            let piece = Piece {
                reservation: info.AllocationBase as usize,
                size: info.RegionSize as u64,
                committed: info.State == MEM_COMMIT,
                private: info.Type == MEM_PRIVATE,
            };
            arenas.push(piece, &in_title);
        }
        if info.State == MEM_COMMIT {
            let kind = match info.Type {
                MEM_PRIVATE => Some(Kind::Private),
                MEM_MAPPED => Some(Kind::Mapped),
                MEM_IMAGE => Some(Kind::Image),
                _ => None,
            };
            if let Some(kind) = kind {
                out.push(Region { base: info.BaseAddress as usize, size: info.RegionSize as u64, kind });
            }
        }
        match (info.BaseAddress as usize).checked_add(info.RegionSize) {
            Some(next) if next > at => at = next,
            _ => break,
        }
    }
    (out, arenas.finish(&in_title))
}

/// The process's memory in bytes: in physical memory, and committed
/// (private bytes).
pub(crate) fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// The PC's memory in bytes: physical memory free, and what is left to
/// commit.
pub(crate) fn system_memory() -> (u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullAvailPageFile)
}

/// What the process heaps hold: bytes allocated and bytes committed
/// (the difference is free but kept), and how many heaps.
fn heaps() -> (u64, u64, usize) {
    use windows_sys::Win32::System::Memory::{GetProcessHeaps, HEAP_SUMMARY, HeapSummary};
    // SAFETY: plain queries; the handle array is sized by the first call
    // (and some room for heaps made since).
    unsafe {
        let n = GetProcessHeaps(0, std::ptr::null_mut()) as usize;
        let mut handles = vec![std::ptr::null_mut(); n + 8];
        let n = (GetProcessHeaps(handles.len() as u32, handles.as_mut_ptr()) as usize).min(handles.len());
        let (mut allocated, mut committed) = (0u64, 0u64);
        for &h in &handles[..n] {
            let mut s: HEAP_SUMMARY = std::mem::zeroed();
            s.cb = size_of::<HEAP_SUMMARY>() as u32;
            if HeapSummary(h, 0, &mut s) != 0 {
                allocated += s.cbAllocated as u64;
                committed += s.cbCommitted as u64;
            }
        }
        (allocated, committed, n)
    }
}

/// Whether the line is made (only with `VICTORY_PROCESS_MEMORY=1`; off by default).
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::live_once!("VICTORY_PROCESS_MEMORY", ON, |live| crate::live::var_os(&live, "VICTORY_PROCESS_MEMORY").is_some_and(|v| v == "1"))
}

/// `VICTORY_PROCESS_MEMORY_ONE_THREAD=1`: every walk on one thread kept for
/// the run, instead of a new thread each time (stall study, 2026-12-01: the
/// two 7 s parks began 60–80 ms after a walk ended, about when its thread
/// ends; this arm keeps the walk and drops the thread's start and end).
fn one_thread() -> bool {
    static ONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::live_once!("VICTORY_PROCESS_MEMORY_ONE_THREAD", ONE, |live| crate::live::var_os(&live, "VICTORY_PROCESS_MEMORY_ONE_THREAD").is_some_and(|v| v == "1"))
}

/// Starts the line on a thread of its own; called with the frame-rate
/// line's five-second part. A walk still running when the next is due is
/// not doubled.
pub(crate) fn line() {
    static WALKING: AtomicBool = AtomicBool::new(false);
    if !on() || WALKING.swap(true, Relaxed) {
        return;
    }
    if one_thread() {
        // One thread for every walk, woken here: no thread starts or ends
        // (with the title's thread notices, under the loader lock) every 5 s.
        static DUE: AtomicBool = AtomicBool::new(false);
        static WALKER: std::sync::OnceLock<Option<std::thread::Thread>> = std::sync::OnceLock::new();
        let walker = WALKER.get_or_init(|| {
            std::thread::Builder::new()
                .name("victory-process-memory".into())
                .spawn(|| {
                    loop {
                        std::thread::park();
                        if DUE.swap(false, std::sync::atomic::Ordering::AcqRel) {
                            log();
                            WALKS[0].fetch_add(1, Relaxed);
                            WALKING.store(false, Relaxed);
                        }
                    }
                })
                .ok()
                .map(|h| h.thread().clone())
        });
        match walker {
            Some(walker) => {
                DUE.store(true, std::sync::atomic::Ordering::Release);
                walker.unpark();
            }
            None => WALKING.store(false, Relaxed),
        }
        return;
    }
    let started = std::thread::Builder::new().name("victory-process-memory".into()).spawn(|| {
        log();
        WALKS[0].fetch_add(1, Relaxed);
        WALKING.store(false, Relaxed);
    });
    if started.is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// Walks done, and the thread id of the last walk (tests: one thread arm).
static WALKS: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

fn log() {
    static N: AtomicU64 = AtomicU64::new(0);
    // SAFETY: no arguments.
    WALKS[1].store(u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }), Relaxed);
    // The walk's start and end, each on a line of its own, so a stall of the
    // whole process can be lined up with it (the summary line below comes
    // after the counters are gathered too).
    let n = N.fetch_add(1, Relaxed) + 1;
    tracing::info!(n, "process memory: the walk of the address space begins");
    let started = std::time::Instant::now();
    let (working, private) = process_memory();
    let (regions, arenas) = walk();
    let census = tally(regions, |at| at < HOST);
    let walked = started.elapsed();
    tracing::info!(n, ms = walked.as_millis() as u64, regions = census.regions, "process memory: the walk of the address space ends");
    let mb = |b: u64| b >> 20;
    let (free, _) = system_memory();
    let [shaders, shader_bytes, translated, translated_bytes, library, saved, trimmed] = crate::pipeline::kept();
    if let Some(line) = crate::pipeline::dxil_line() {
        tracing::info!(n, "process memory: translations (VICTORY_DROP_DXIL): {line}");
    }
    let copies = crate::shadow::live_copies();
    let [mirror_file, mirror_private, system_sides, second_sides, spilled] = crate::shadow::copy_places();
    let lazy = crate::shadow::LAZY_CPU[0].load(Relaxed);
    let copies_commit = copies_in_commit(copies[1], mirror_file, lazy, second_sides, spilled);
    let staging = crate::texture::live_staging_bytes();
    let [lists_held, lists_held_bytes] = [crate::host::ALIVE[6].load(Relaxed), crate::host::ALIVE[7].load(Relaxed)];
    let heap = [HEAP_BLOCKS[0].load(Relaxed), HEAP_BLOCKS[1].load(Relaxed)];
    let sections = [SECTIONS[0].load(Relaxed), SECTIONS[1].load(Relaxed)];
    // The pipeline library's file is mapped: file pages, not commit.
    let mapped_other = census.mapped[1].saturating_sub(library);
    // Ours, in the process's own commit. The texture staging and the upload
    // buffers are the card driver's (system memory it shares with the card).
    // The copies' CPU mirrors in temporary files are mapped, not commit
    // (counted in "mapped" above): only the copies' private bytes are ours here.
    let ours = shader_bytes + translated_bytes + copies_commit + heap[1];
    let found = census.private[0] + census.mapped[0] + ours;
    let seen = census.private[0] + census.private[1] + census.mapped[0] + mapped_other;
    let heaps = if std::env::var_os("VICTORY_PROCESS_HEAPS").is_some_and(|v| v != "0") {
        let (allocated, committed, n) = heaps();
        format!(
            "; the process's {n} heaps hold {} MB in blocks and {} MB committed ({} MB free but kept)",
            mb(allocated),
            mb(committed),
            mb(committed.saturating_sub(allocated))
        )
    } else {
        String::new()
    };
    // With `VICTORY_COPY_SKIP_ZERO`: what it left unwritten, and what is still as made.
    let zero_skip = crate::shadow::zero_skip_stats().map_or_else(String::new, |[left, known]| {
        format!(
            "; with VICTORY_COPY_SKIP_ZERO: {} MB of title zeros left unwritten in copies so far (counted at each refresh), \
             {} MB of the live two-sided copies' 4 KiB blocks still as made (zeros, never written)",
            mb(left),
            mb(known)
        )
    });
    let wc_left = wc_left_text(crate::shadow::wc_left_copies());
    let owners: Vec<(Option<(bool, String)>, u64)> =
        arenas.found.iter().map(|&(base, held)| (arena_owner(base), held)).collect();
    let arena_owners =
        arena_owners_text(&owners, crate::mipurge::stats().map(|m| (m.committed, m.reserved)));
    let rust_heap = rust_heap_text(
        &arenas,
        crate::resource::title_memory_from_ours(),
        [AUDIO_BLOCKS[0].load(Relaxed), AUDIO_BLOCKS[1].load(Relaxed)],
        crate::texture::READ_HELD.load(Relaxed),
        crate::shadow::snapshot_pool(),
        crate::heapcount::live(),
    );
    // With `VICTORY_TITLE_PAGES=1`: the part of that title memory in the system's pages, not the arenas.
    let title_pages = match crate::titlepages::live() {
        [0, _] => String::new(),
        [blocks, bytes] => format!(
            "; of the title memory given out, from the system's demand-zero pages instead of the arenas (VICTORY_TITLE_PAGES): {blocks} blocks, {} MB",
            mb(bytes)
        ),
    };
    // With `VICTORY_HEAP_DIRECT_MB=<n>`: the big blocks of our heap that are reservations of their own.
    let direct = match crate::heapdirect::on() {
        None => String::new(),
        Some(min) => {
            let [blocks, bytes, made, refused] = crate::heapdirect::live();
            format!(
                "; our heap's blocks of {} MiB and more straight from the system (VICTORY_HEAP_DIRECT_MB): {blocks} \
                 alive, {} MB, {made} made since the start, {refused} releases refused",
                min >> 20,
                mb(bytes)
            )
        }
    };
    let biggest: Vec<String> = census
        .biggest
        .iter()
        .map(|&(at, b, k)| format!("{at:#x} {} MB {}", mb(b), if k == Kind::Private { "private" } else { "mapped" }))
        .collect();
    tracing::info!(
        n,
        "process memory: {} MB private by the system ({} MB in memory), {} MB committed found by address in {} regions \
         ({} ms): at console addresses (the title's own) {} MB private and {} MB mapped ({} sections made, {} MB \
         reserved), at host addresses {} MB private (the layer's heap, stacks, the driver) and {} MB mapped (without the \
         pipeline library's file, {} MB), images {} MB; the PC has {} MB free | held by us, in the process: shader \
         containers {} ({} MB), translated shaders {} ({} MB host code), host copies of title memory {} ({} MB) [their storage \
         in the PC's memory: {} MB private commit, {} MB CPU mirrors in temporary files, {} MB with no CPU mirror yet (VICTORY_MIRROR_LAZY, nothing in the PC's memory beyond the card side); of the commit {} MB private \
         mirrors, {} MB sides the card reads in system memory, of them {} MB second sides beside a mirror, {} MB \
         ray-tracing sides spilled], XMem heap blocks {} ({} MB); the pipeline library file {} MB, last save {} MB, {} MB let go from memory | in the \
         PC's memory shared with the card: staging of textures {} MB, upload buffers held by lists {} ({} MB) | named \
         {} MB, unnamed {} MB of the private bytes; largest at host addresses: {}{heaps}{zero_skip}{wc_left}{rust_heap}{arena_owners}{title_pages}{direct}",
        mb(private),
        mb(working),
        mb(seen),
        census.regions,
        walked.as_millis(),
        mb(census.private[0]),
        mb(census.mapped[0]),
        sections[0],
        mb(sections[1]),
        mb(census.private[1]),
        mb(mapped_other),
        mb(library),
        mb(census.image),
        mb(free),
        shaders,
        mb(shader_bytes),
        translated,
        mb(translated_bytes),
        copies[0],
        mb(copies[1]),
        mb(copies_commit),
        mb(mirror_file),
        mb(lazy),
        mb(mirror_private),
        mb(system_sides),
        mb(second_sides),
        mb(spilled),
        heap[0],
        mb(heap[1]),
        mb(library),
        mb(saved),
        mb(trimmed),
        mb(staging),
        lists_held,
        mb(lists_held_bytes),
        mb(found),
        mb(private.saturating_sub(found)),
        if biggest.is_empty() { "none".to_owned() } else { biggest.join(", ") },
    );
}

/// The line's part on the two-sided copies whose declared shader writes stay on the card
/// (`VICTORY_WC_NO_BACK`; [`crate::shadow::wc_left_copies`]): their count and the title bytes they
/// cover. Their CPU mirrors (temporary files with `VICTORY_CARD_CPU_FILE=1`) are part of "CPU
/// mirrors in temporary files". Nothing when there are none.
pub(crate) fn wc_left_text([copies, bytes]: [u64; 2]) -> String {
    if copies == 0 {
        return String::new();
    }
    format!(
        "; two-sided copies whose shader writes stay on the card, their CPU mirrors no merge baseline \
         (VICTORY_WC_NO_BACK): {copies} ({} MB)",
        bytes >> 20
    )
}

/// Which allocator made the arena-shaped reservation at `base`: whether it is ours, and the file
/// name of the module that holds it. A mimalloc arena starts with its header, whose `subproc`
/// (+24, in mimalloc v3 before and at 3.3.2) points at the static `_mi_subproc_main` of the
/// mimalloc that made it, so into that module's data. `None` if the header is not recognised:
/// not committed, not readable, or pointing into no module (not an arena of mimalloc's).
pub(crate) fn arena_owner(base: usize) -> Option<(bool, String)> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    /// PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY and their executable forms.
    const READABLE: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
    // SAFETY: plain data the call fills in; a query of our own address space.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let read = unsafe { VirtualQuery(base as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
    if read == 0
        || info.State != MEM_COMMIT
        || info.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0
        || info.Protect & READABLE == 0
        || info.BaseAddress as usize != base
        || info.RegionSize < 32
    {
        return None;
    }
    // Read through the system, not directly: another module may release or protect a
    // reservation of its own between the query and the read (a fault would end the process).
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut subproc = 0usize;
    let mut got = 0usize;
    // SAFETY: reads into `subproc`, of the size given; the source may be gone (then it fails).
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), (base + 24) as *const _, (&raw mut subproc).cast(), size_of::<usize>(), &mut got)
    } != 0;
    if !ok || got != size_of::<usize>() {
        return None;
    }
    let (module, file) = crate::heapsites::module_of(subproc)?;
    let (own, _) = crate::heapsites::module_of(arena_owner as *const () as usize)?;
    Some((module == own, file))
}

/// The line's part on who made the arena-shaped reservations ([`arena_owner`] of each, with its
/// committed bytes), and our mimalloc's own committed and reserved bytes (`mine`).
pub(crate) fn arena_owners_text(owners: &[(Option<(bool, String)>, u64)], mine: Option<(u64, u64)>) -> String {
    let mb = |b: u64| b >> 20;
    let mut by: Vec<(String, u64, u64)> = Vec::new();
    for (owner, held) in owners {
        let name = match owner {
            Some((true, file)) => format!("ours ({file})"),
            Some((false, file)) => file.clone(),
            None => "no arena header recognised".to_owned(),
        };
        match by.iter().position(|(n, _, _)| *n == name) {
            Some(i) => {
                by[i].1 += 1;
                by[i].2 += *held;
            }
            None => by.push((name, 1, *held)),
        }
    }
    by.sort_by_key(|e| std::cmp::Reverse(e.2));
    let mut text = String::new();
    if !by.is_empty() {
        let parts: Vec<String> = by.iter().map(|(n, c, b)| format!("{n} {c}, {} MB", mb(*b))).collect();
        text += &format!(
            "; those reservations by the allocator that made them (the module their arena header points into): {}",
            parts.join("; ")
        );
    }
    if let Some((committed, reserved)) = mine {
        text += &format!("; our mimalloc's own count: {} MB committed, {} MB reserved", mb(committed), mb(reserved));
    }
    text
}

/// The line's part on our Rust heap: the arenas' shape from the walk, the title memory given out
/// of it ([`crate::resource::title_memory_from_ours`] and the title's audio memory, [`audio_block`]:
/// the title's, though at host addresses), the layer's own holders that the census cannot tell
/// apart (texture read buffers, the snapshot pool), and with `VICTORY_HEAP_COUNT=1` our live blocks
/// ([`crate::heapcount::live`]) and what the arenas have committed beyond them (mimalloc's own keeping: freed pages not decommitted yet, pages partly
/// used, its bookkeeping).
pub(crate) fn rust_heap_text(
    arenas: &Arenas,
    title_from_ours: [u64; 2],
    audio: [u64; 2],
    texture_reads: u64,
    snapshots: [u64; 2],
    live: Option<[u64; 2 * crate::heapcount::CLASSES]>,
) -> String {
    let mb = |b: u64| b >> 20;
    let mut text = format!(
        "; private reservations of 1 GiB at host addresses (the shape of mimalloc's arenas: ours and the driver's, \
         split below): {}, {} MB committed; of our heap, title memory given out (heaps the title made, descriptor heaps): {} blocks, {} MB; \
         the title's audio memory: {} blocks, {} MB; the threads' texture read buffers {} MB; \
         snapshot buffers kept for reuse {} ({} MB)",
        arenas.count,
        mb(arenas.committed),
        title_from_ours[0],
        mb(title_from_ours[1]),
        audio[0],
        mb(audio[1]),
        mb(texture_reads),
        snapshots[0],
        mb(snapshots[1]),
    );
    if let Some(l) = live {
        const C: usize = crate::heapcount::CLASSES;
        let bytes: u64 = l[..C].iter().fold(0u64, |s, &v| s.wrapping_add(v));
        let blocks: u64 = l[C..].iter().fold(0u64, |s, &v| s.wrapping_add(v));
        text += &format!(
            "; our Rust heap's live blocks (VICTORY_HEAP_COUNT): {} MB in {} blocks (under 4 KiB {} MB in {}, to 64 KiB \
             {} MB in {}, to 1 MiB {} MB in {}, to 16 MiB {} MB in {}, larger {} MB in {}); the arenas' commit beyond \
             them {} MB",
            mb(bytes),
            blocks,
            mb(l[0]),
            l[C],
            mb(l[1]),
            l[C + 1],
            mb(l[2]),
            l[C + 2],
            mb(l[3]),
            l[C + 3],
            mb(l[4]),
            l[C + 4],
            mb(arenas.committed.saturating_sub(bytes)),
        );
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(base: usize, size: u64, kind: Kind) -> Region {
        Region { base, size, kind }
    }

    #[test]
    fn regions_are_sorted_by_owner() {
        let title = |at: usize| (0x1000..0x9000).contains(&at);
        let c = tally(
            [
                region(0x1000, 10, Kind::Private),
                region(0x2000, 20, Kind::Mapped),
                region(0x10000, 30, Kind::Private),
                region(0x20000, 40, Kind::Mapped),
                region(0x30000, 50, Kind::Image),
                region(0x4000, 60, Kind::Image),
            ],
            title,
        );
        assert_eq!(c.private, [10, 30]);
        assert_eq!(c.mapped, [20, 40]);
        assert_eq!(c.image, 110, "an image is an image wherever it lies");
        assert_eq!(c.regions, 6);
    }

    #[test]
    fn the_largest_regions_at_host_addresses_are_named_in_order() {
        let c = tally((0..10).map(|i| region(0x10_0000 + i * 0x1000, (i as u64 % 5) * 7 + 1, Kind::Private)), |_| false);
        let sizes: Vec<u64> = c.biggest.iter().map(|b| b.1).collect();
        assert_eq!(sizes.len(), BIGGEST);
        assert!(sizes.windows(2).all(|w| w[0] >= w[1]), "{sizes:?}");
        assert_eq!(sizes[0], 29);
        let inside = tally([region(0x10, 1 << 30, Kind::Private)], |_| true);
        assert!(inside.biggest.is_empty(), "the title's own are not asked about");
    }

    #[test]
    fn the_copies_left_on_the_card_are_named_only_when_there_are_some() {
        assert_eq!(wc_left_text([0, 0]), "");
        assert_eq!(
            wc_left_text([3, (90 << 20) | 5]),
            "; two-sided copies whose shader writes stay on the card, their CPU mirrors no merge baseline \
             (VICTORY_WC_NO_BACK): 3 (90 MB)"
        );
    }

    #[test]
    fn copies_in_commit_leave_out_file_mirrors_and_count_second_sides() {
        const MB: u64 = 1 << 20;
        // Census run 2026-12-01 (PID 28880), medians: 5599 MB of title bytes, 3719 MB of them
        // two-sided with a mirror in a temporary file; ~1530 MB second sides in system memory.
        assert_eq!(copies_in_commit(5599 * MB, 3719 * MB, 0, 1530 * MB, 0), (1880 + 1530) * MB);
        // Every copy two-sided, card sides on the card, mirrors in files: nothing in commit.
        assert_eq!(copies_in_commit(100 * MB, 100 * MB, 0, 0, 0), 0);
        // One side each: all of it.
        assert_eq!(copies_in_commit(100 * MB, 0, 0, 0, 0), 100 * MB);
        // A mirror in a file, its card side in system memory: once, the second side.
        assert_eq!(copies_in_commit(10 * MB, 10 * MB, 0, 10 * MB, 0), 10 * MB);
        // Mirror rounding (64 KiB) past the exact title lengths does not wrap.
        assert_eq!(copies_in_commit(1000, 65536, 0, 0, 4096), 4096);
        // VICTORY_MIRROR_LAZY, bench shift 4 arm B3 (2026-12-01 19:01, medians in the window):
        // 5835 MB of title bytes, 352 MB file mirrors, 5676 MB with no mirror, 832 MB second
        // sides. Without the lazy term the line said 6314 MB; the copies hold only the sides.
        assert_eq!(copies_in_commit(5835 * MB, 352 * MB, 5676 * MB, 832 * MB, 0), 832 * MB);
        assert_eq!(copies_in_commit(5835 * MB, 352 * MB, 0, 832 * MB, 0), 6315 * MB);
        // No wrap if a rounding pushes mirrors plus lazy bytes past the title bytes.
        assert_eq!(copies_in_commit(100 * MB, 60 * MB, 50 * MB, 0, 0), 0);
    }

    fn piece(reservation: usize, size: u64, committed: bool, private: bool) -> Piece {
        Piece { reservation, size, committed, private }
    }

    /// Census run 2026-12-01 (PID 28880): six private reservations of 1,024 MB, 636 to 1,023 MB
    /// of each committed in pieces; other reservations are not arenas.
    #[test]
    fn arenas_are_private_reservations_of_one_gib_at_host_addresses() {
        const MB: u64 = 1 << 20;
        let gib = 1024 * MB;
        let arena = |base: usize, committed: u64| {
            // Committed and reserved pieces alternate within one reservation.
            vec![
                piece(base, committed / 2, true, true),
                piece(base, 64 * MB, false, true),
                piece(base, committed - committed / 2, true, true),
                piece(base, gib - 64 * MB - committed, false, true),
            ]
        };
        let mut all = Vec::new();
        all.extend(arena(0x257_0000_0000, 636 * MB));
        // A smaller private reservation: not an arena.
        all.push(piece(0x258_0000_0000, 512 * MB, true, true));
        all.extend(arena(0x25c_0256_0000, 1023 * MB - 64 * MB));
        // 1 GiB of mapped memory (a section view): not ours.
        all.push(piece(0x25d_0000_0000, gib, true, false));
        // 1 GiB private at a console address: the title's.
        all.push(piece(0x10_0000_0000, gib, true, true));
        // Two reservations of 1 GiB one after the other are two arenas, not one of 2 GiB.
        all.extend(arena(0x261_0000_0000, 700 * MB));
        all.extend(arena(0x261_4000_0000, 800 * MB));
        let a = arenas(all, |at| at < 1 << 40);
        assert_eq!(a.count, 4);
        assert_eq!(a.committed, (636 + 959 + 700 + 800) * MB);
        // A reservation of 2 GiB is not an arena's shape (nor the first eight arenas').
        assert_eq!(arenas([piece(0x300_0000_0000, 2 * gib, true, true)], |_| false), Arenas::default());
        assert_eq!(arenas(std::iter::empty(), |_| false), Arenas::default());
    }

    #[test]
    fn arena_owners_are_summed_by_module_largest_first() {
        const MB: u64 = 1 << 20;
        let owners = [
            (Some((false, "nvwgf2umx.dll".to_owned())), 1000 * MB),
            (Some((true, "victory.exe".to_owned())), 900 * MB),
            (Some((false, "nvwgf2umx.dll".to_owned())), 800 * MB),
            (None, 5 * MB),
            (Some((false, "nvgpucomp64.dll".to_owned())), 500 * MB),
        ];
        let t = arena_owners_text(&owners, Some((950 * MB, 2048 * MB)));
        assert!(
            t.contains("points into): nvwgf2umx.dll 2, 1800 MB; ours (victory.exe) 1, 900 MB; nvgpucomp64.dll 1, 500 MB; no arena header recognised 1, 5 MB"),
            "{t}"
        );
        assert!(t.ends_with("our mimalloc's own count: 950 MB committed, 2048 MB reserved"), "{t}");
        assert_eq!(arena_owners_text(&[], None), "");
    }

    /// The arena holding one of this process's blocks is found as ours (the test binary links
    /// mimalloc as its global allocator; a reservation's base is its arena's header).
    #[test]
    fn this_process_arena_is_ours() {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        let held = std::hint::black_box(vec![1u8; 4096]);
        // SAFETY: plain data the call fills in; a query of our own address space.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        unsafe { VirtualQuery(held.as_ptr().cast(), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        let base = info.AllocationBase as usize;
        let owner = arena_owner(base);
        assert!(matches!(owner, Some((true, _))), "{owner:?} at {base:#x}");
        drop(held);
    }

    #[test]
    fn the_rust_heap_part_says_live_blocks_only_when_counted() {
        const MB: u64 = 1 << 20;
        let a = Arenas { count: 6, committed: 5620 * MB, ..Arenas::default() };
        let off = rust_heap_text(&a, [3, 700 * MB], [2, 658 * MB], 96 * MB, [7, 300 * MB], None);
        assert!(off.contains(": 6, 5620 MB committed"), "{off}");
        assert!(off.contains("descriptor heaps): 3 blocks, 700 MB"), "{off}");
        assert!(off.contains("the title's audio memory: 2 blocks, 658 MB"), "{off}");
        assert!(off.contains("texture read buffers 96 MB"), "{off}");
        assert!(off.contains("snapshot buffers kept for reuse 7 (300 MB)"), "{off}");
        assert!(!off.contains("VICTORY_HEAP_COUNT"), "{off}");
        // Bytes by class, then blocks by class.
        let live = [100 * MB, 200 * MB, 300 * MB, 400 * MB, 1000 * MB, 5, 6, 7, 8, 9];
        let on = rust_heap_text(&a, [0, 0], [0, 0], 0, [0, 0], Some(live));
        assert!(on.contains("2000 MB in 35 blocks"), "{on}");
        assert!(on.contains("larger 1000 MB in 9"), "{on}");
        assert!(on.contains("beyond them 3620 MB"), "{on}");
        // Live bytes over the arenas' commit (blocks outside arenas): no wrap.
        let over = rust_heap_text(&Arenas::default(), [0, 0], [0, 0], 0, [0, 0], Some(live));
        assert!(over.contains("beyond them 0 MB"), "{over}");
    }

    #[test]
    fn a_walk_of_this_process_finds_what_it_holds() {
        let big = vec![1u8; 64 << 20];
        let c = tally(committed_regions(), |_| false);
        assert!(c.private[1] >= 64 << 20, "{} MB private", c.private[1] >> 20);
        assert!(c.image > 0);
        assert!(c.regions > 10);
        drop(big);
    }

    #[test]
    fn with_one_thread_every_walk_runs_on_the_same_thread() {
        // SAFETY: no other test reads or writes these variables.
        unsafe {
            std::env::set_var("VICTORY_PROCESS_MEMORY", "1");
            std::env::set_var("VICTORY_PROCESS_MEMORY_ONE_THREAD", "1");
        };
        let mut walkers = Vec::new();
        for _ in 0..3 {
            let done = WALKS[0].load(Relaxed);
            line();
            let began = std::time::Instant::now();
            while WALKS[0].load(Relaxed) == done {
                assert!(began.elapsed() < std::time::Duration::from_secs(60), "the walk did not come");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            walkers.push(WALKS[1].load(Relaxed));
        }
        // SAFETY: no arguments.
        let me = u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
        assert!(walkers.iter().all(|&w| w == walkers[0] && w != me), "{walkers:?}");
    }
}
