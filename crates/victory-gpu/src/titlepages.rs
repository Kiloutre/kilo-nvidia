//! Big blocks of title memory from the system's demand-zero pages instead of our Rust heap
//! (`VICTORY_TITLE_PAGES=1`, read once at the first block; off by default).
//!
//! `resource::Memory::new` gives the title zeroed memory out of the global allocator (mimalloc):
//! the heaps it makes through the device, descriptor heaps not placed in title memory, committed
//! resources when the runtime names no allocator. mimalloc v3 zeroes such a block itself
//! (`_mi_page_malloc_zero`: `memset` of the whole block) unless all of its arena slices are fresh
//! from the system: an arena slice ever used is marked dirty for good (`slices_dirty`, never
//! cleared on purge), and one not purged yet is still committed. So a heap the title makes after
//! the arena has been used is written over in full at once: every page of it is in memory and
//! private, whether the title ever touches it or not. The 2026-12-02 census (PID 15688) found
//! ~0.4 GiB of resident zero pages in the six arenas. Freed, such a block stays committed in the
//! arena until a purge runs.
//!
//! With the switch, a block of [`MIN`] bytes or more comes from `VirtualAlloc` instead (reserved
//! top-down, so far above the console addresses below 1 TiB, and committed): the system gives
//! zero pages on first touch, so a page the title never writes costs commit but no memory, and
//! nothing is written to zero it. Freed, it goes back to the system at once (`MEM_RELEASE`).
//! Contents are the same (zeros), so is the alignment asked for; only the place differs.
//! Smaller blocks stay in mimalloc (a system call per block would cost more than it saves).

use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Blocks this large and larger come from the system with the switch.
pub(crate) const MIN: usize = 1 << 20;
/// The system's reservation granularity: `VirtualAlloc` aligns to it by itself.
const GRANULE: usize = 64 << 10;
/// Console addresses lie below this; a block must lie above.
const HOST: usize = 1 << 40;

/// Blocks from the system alive, and their bytes.
static LIVE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Whether big blocks come from the system (`VICTORY_TITLE_PAGES=1`), read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_TITLE_PAGES").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                min_kib = MIN >> 10,
                "title memory given out of ours (heaps, descriptor heaps) of 1 MiB and more comes from the system's \
                 demand-zero pages, not mimalloc (VICTORY_TITLE_PAGES=1)"
            );
        }
        on
    })
}

/// Blocks from the system alive, and their bytes.
pub(crate) fn live() -> [u64; 2] {
    [LIVE[0].load(Relaxed), LIVE[1].load(Relaxed)]
}

/// A block of zero pages from the system: where it starts, and the reservation to give back.
pub(crate) struct Block {
    pub(crate) at: NonNull<u8>,
    pub(crate) reservation: usize,
}

/// `size` zeroed bytes aligned to `align` (a power of two), from the system, above 1 TiB;
/// `None` if refused (the caller falls back to its allocator).
pub(crate) fn take(size: usize, align: usize) -> Option<Block> {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
    const MEM_TOP_DOWN: u32 = 0x0010_0000;
    if size == 0 || !align.is_power_of_two() {
        return None;
    }
    // Beyond the granularity, room to slide up to the alignment (address space only).
    let reserve = if align <= GRANULE { size } else { size.checked_add(align)? };
    // SAFETY: a fresh reservation of our own.
    let base = unsafe { VirtualAlloc(std::ptr::null(), reserve, MEM_RESERVE | MEM_TOP_DOWN, PAGE_READWRITE) } as usize;
    if base == 0 {
        return None;
    }
    let at = (base + align - 1) & !(align - 1);
    // SAFETY: inside the reservation just made: `at + size <= base + reserve`.
    let committed = if at >= HOST { unsafe { VirtualAlloc(at as *const _, size, MEM_COMMIT, PAGE_READWRITE) } } else { std::ptr::null_mut() };
    if committed.is_null() {
        // SAFETY: the reservation just made, released whole.
        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        return None;
    }
    let at = NonNull::new(committed.cast::<u8>())?;
    LIVE[0].fetch_add(1, Relaxed);
    LIVE[1].fetch_add(size as u64, Relaxed);
    Some(Block { at, reservation: base })
}

/// Gives a block of `size` bytes from [`take`] back to the system.
///
/// # Safety
/// `reservation` is a [`Block::reservation`] not given back yet, and nothing uses its memory
/// any more.
pub(crate) unsafe fn give_back(reservation: usize, size: usize) {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: the caller's contract: a reservation of ours, released whole.
    unsafe { VirtualFree(reservation as *mut _, 0, MEM_RELEASE) };
    LIVE[0].fetch_sub(1, Relaxed);
    LIVE[1].fetch_sub(size as u64, Relaxed);
}

/// Blocks given out by [`alloc_zeroed`] from the system: address, reservation.
static TAKEN: std::sync::Mutex<std::collections::BTreeMap<usize, usize>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// Zeroed title memory for `layout` (the title's audio memory, `victory_hle`): from the system's
/// pages with the switch and [`MIN`] bytes or more, else from the global allocator. Null if
/// refused. Give it back with [`dealloc`].
///
/// # Safety
/// As [`std::alloc::alloc_zeroed`]: `layout` has a non-zero size.
pub unsafe fn alloc_zeroed(layout: std::alloc::Layout) -> *mut u8 {
    if layout.size() >= MIN
        && on()
        && let Some(b) = take(layout.size(), layout.align())
    {
        TAKEN.lock().unwrap_or_else(|e| e.into_inner()).insert(b.at.as_ptr() as usize, b.reservation);
        return b.at.as_ptr();
    }
    // SAFETY: the caller's contract.
    unsafe { std::alloc::alloc_zeroed(layout) }
}

/// Gives back a block from [`alloc_zeroed`].
///
/// # Safety
/// `at` came from [`alloc_zeroed`] with this `layout`, is not given back yet, and is used no more.
pub unsafe fn dealloc(at: *mut u8, layout: std::alloc::Layout) {
    if layout.size() >= MIN && on() {
        let taken = TAKEN.lock().unwrap_or_else(|e| e.into_inner()).remove(&(at as usize));
        if let Some(reservation) = taken {
            // SAFETY: taken by `alloc_zeroed` with this size; the caller uses it no more.
            unsafe { give_back(reservation, layout.size()) };
            return;
        }
    }
    // SAFETY: the caller's contract: from the global allocator with this layout.
    unsafe { std::alloc::dealloc(at, layout) }
}

/// Pages of `[at, at + len)` in this process's working set (in memory), by `QueryWorkingSetEx`.
#[cfg(test)]
pub(crate) fn resident_pages(at: usize, len: usize) -> usize {
    use windows_sys::Win32::System::ProcessStatus::K32QueryWorkingSetEx;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut asked: Vec<[usize; 2]> = (at & !0xfff..at + len).step_by(4096).map(|p| [p, 0]).collect();
    let mut present = 0;
    for chunk in asked.chunks_mut(1 << 16) {
        // SAFETY: entries of two words (address, attributes), as the call fills them.
        let ok = unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), chunk.as_mut_ptr().cast(), (chunk.len() * 16) as u32) };
        if ok != 0 {
            present += chunk.iter().filter(|a| a[1] & 1 != 0).count();
        }
    }
    present
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state_at(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the call fills in; a query of our own address space.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        unsafe { VirtualQuery(at as *const _, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        info.State
    }

    /// Correctness: zeroed, aligned as asked, above 1 TiB, committed and writable, then given
    /// back.
    #[test]
    fn blocks_are_zeroed_aligned_above_one_tib_and_given_back() {
        use windows_sys::Win32::System::Memory::MEM_COMMIT;
        for (size, align) in [(MIN, 4096), (3 * MIN + 4096, 64 << 10), (64 << 20, 4 << 20), (MIN + 1, 2 << 20)] {
            let b = take(size, align).expect("pages from the system");
            let at = b.at.as_ptr() as usize;
            assert!(at >= HOST, "{at:#x}");
            assert_eq!(at % align, 0, "{at:#x} aligned to {align:#x}");
            // SAFETY: `size` bytes of ours.
            let bytes = unsafe { std::slice::from_raw_parts_mut(b.at.as_ptr(), size) };
            assert!(bytes.iter().step_by(4093).all(|&v| v == 0) && bytes[size - 1] == 0, "zeroed");
            bytes[0] = 1;
            bytes[size - 1] = 2;
            assert_eq!((bytes[0], bytes[size - 1]), (1, 2));
            let before = live();
            assert!(before[0] >= 1 && before[1] >= size as u64);
            assert_eq!(state_at(at), MEM_COMMIT, "committed");
            // SAFETY: the block just taken, used no more. (Whether the range is free afterwards
            // is not asked: tests in parallel take top-down reservations, often the same hole.)
            unsafe { give_back(b.reservation, size) };
        }
        assert!(take(MIN, 3).is_none(), "an alignment not a power of two is refused");
    }

    /// The audio path's pair: whichever source the switch picks in this process, a block comes
    /// back zeroed and goes back to where it came from.
    #[test]
    fn audio_blocks_go_back_where_they_came_from() {
        for size in [4096usize, MIN, 5 * MIN + 16] {
            let layout = std::alloc::Layout::from_size_align(size, 16).unwrap();
            // SAFETY: a non-zero size.
            let at = unsafe { alloc_zeroed(layout) };
            assert!(!at.is_null());
            // SAFETY: `size` bytes of ours.
            let bytes = unsafe { std::slice::from_raw_parts_mut(at, size) };
            assert!(bytes[0] == 0 && bytes[size - 1] == 0);
            bytes[size / 2] = 9;
            let system = TAKEN.lock().unwrap().contains_key(&(at as usize));
            assert_eq!(system, size >= MIN && on());
            // SAFETY: from `alloc_zeroed` with this layout.
            unsafe { dealloc(at, layout) };
            assert!(!TAKEN.lock().unwrap().contains_key(&(at as usize)));
        }
    }

    /// The saving, measured with the global allocator's arenas used first (as in a game that has
    /// been running): a 256 MiB zeroed block of title memory from mimalloc against one from the
    /// system, before and after the "title" writes one page in ten. With the system's pages only
    /// what is written is in memory; mimalloc's are said for comparison (all in memory when it
    /// reused dirty slices and zeroed them itself, few if it happened to get fresh ones).
    #[test]
    fn untouched_pages_of_a_title_block_cost_no_memory() {
        const SIZE: usize = 256 << 20;
        const PAGES: usize = SIZE / 4096;
        // Arena slices used and freed (dirty), as after loading.
        let used = std::hint::black_box(vec![1u8; SIZE]);
        drop(used);
        let write_tenth = |at: *mut u8| {
            for p in (0..PAGES).step_by(10) {
                // SAFETY: inside the block of `SIZE` bytes.
                unsafe { at.add(p * 4096).write_volatile(7) };
            }
        };
        let layout = std::alloc::Layout::from_size_align(SIZE, 64 << 10).unwrap();
        // SAFETY: a non-zero size.
        let old = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!old.is_null());
        let old_made = resident_pages(old as usize, SIZE);
        write_tenth(old);
        let old_written = resident_pages(old as usize, SIZE);
        // SAFETY: allocated just above with this layout.
        unsafe { std::alloc::dealloc(old, layout) };

        let b = take(SIZE, 64 << 10).expect("pages from the system");
        let new_made = resident_pages(b.at.as_ptr() as usize, SIZE);
        write_tenth(b.at.as_ptr());
        let new_written = resident_pages(b.at.as_ptr() as usize, SIZE);
        // SAFETY: zero where not written, as `alloc_zeroed` gives.
        let zero_between = unsafe { b.at.as_ptr().add(4096 + 17).read() } == 0;
        // SAFETY: the block just taken, used no more.
        unsafe { give_back(b.reservation, SIZE) };

        let mb = |pages: usize| (pages * 4096) >> 20;
        eprintln!(
            "title pages fixture: 256 MiB zeroed block, in memory after making / after writing 1 page in 10: \
             mimalloc {} / {} MB, system pages {} / {} MB",
            mb(old_made),
            mb(old_written),
            mb(new_made),
            mb(new_written)
        );
        assert!(zero_between, "pages not written read as zero");
        assert!(new_made <= PAGES / 100, "made: {new_made} pages in memory");
        let tenth = PAGES.div_ceil(10);
        // (A tenth less allowed: the system may trim the working set meanwhile.)
        assert!((tenth * 9 / 10..=tenth + PAGES / 100).contains(&new_written), "written: {new_written} pages for {tenth}");
    }
}
