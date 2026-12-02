//! Big blocks of our Rust heap straight from the system, not mimalloc's arenas
//! (`VICTORY_HEAP_DIRECT_MB=<n>`: blocks of `n` MiB and more; unset or 0: off).
//!
//! mimalloc keeps what a big block leaves behind: freed, its arena slices stay committed until a
//! purge runs (scheduled `purge_delay` after the free and carried out only when some thread
//! collects, `crate::mipurge`), and a zeroed one is written over in full whenever any of its
//! slices was used before (`slices_dirty` is never cleared). The core dump of 2026-11-29 (PID
//! 37728, an earlier mimalloc v3) held 585 MB of committed arena pages with no live block, 345 MB
//! of them pages of big blocks (186 of the 1 MiB class, six of 16-20 MiB); `scripts/arena_walk.py`
//! of the job reads that out of a dump.
//!
//! With the switch, a block of `n` MiB or more whose alignment the system's 64 KiB reservation
//! granularity gives (all but a few) is a reservation of its own: committed when made, zero pages
//! the system gives on first touch (nothing written to zero it: `alloc_zeroed` is free), and
//! released when freed. Placed top-down, far above the console addresses below 1 TiB.
//!
//! Which way a block goes is a function of its layout and of the switch, which is read once at the
//! first allocation (from the environment that starts the process: a `--set` comes too late, and
//! reading it later would send blocks mimalloc made to `VirtualFree`). So a release always goes
//! back where its block came from. Off, an allocation costs one relaxed load and a compare more.
//!
//! The cost with it: a system call to make and one to release each big block, and the page faults
//! of fresh pages every time, where mimalloc reuses warm ones. Blocks made and freed every frame at
//! that size pay that every frame: judge it by frame times.

use std::alloc::Layout;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

/// The system's reservation granularity: alignments up to it come by themselves.
const GRANULE: usize = 64 << 10;

/// Blocks this large and larger go to the system; `usize::MAX`: off; 0: not read yet.
static MIN: AtomicUsize = AtomicUsize::new(0);

/// Blocks from the system alive, their bytes, and blocks made since the start.
static LIVE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Releases the system refused (`VirtualFree` failed: the block stays, unused).
static REFUSED: AtomicU64 = AtomicU64::new(0);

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

const NAME: [u16; 23] = wide("VICTORY_HEAP_DIRECT_MB");

/// The switch's value as the smallest direct block in bytes: whole MiB from 1 to 65,536;
/// anything else is off (`usize::MAX`).
pub(crate) fn parse(value: &[u16]) -> usize {
    let mut mib = 0usize;
    if value.is_empty() || value.len() > 5 {
        return usize::MAX;
    }
    for &c in value {
        if !(u16::from(b'0')..=u16::from(b'9')).contains(&c) {
            return usize::MAX;
        }
        mib = mib * 10 + usize::from(c - u16::from(b'0'));
    }
    if (1..=65_536).contains(&mib) { mib << 20 } else { usize::MAX }
}

#[cold]
fn read_switch() -> usize {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut value = [0u16; 16];
    // SAFETY: a NUL-terminated name and a buffer of the length given.
    let n = unsafe { GetEnvironmentVariableW(NAME.as_ptr(), value.as_mut_ptr(), value.len() as u32) } as usize;
    let min = if n < value.len() { parse(&value[..n]) } else { usize::MAX };
    // The first to decide decides for all (a racing caller read the same environment).
    match MIN.compare_exchange(0, min, Relaxed, Relaxed) {
        Ok(_) => min,
        Err(was) => was,
    }
}

/// The smallest block that goes to the system (`usize::MAX`: off). Allocates nothing.
#[inline]
fn min() -> usize {
    match MIN.load(Relaxed) {
        0 => read_switch(),
        m => m,
    }
}

/// Whether a block of `size` bytes aligned to `align` goes to the system, with `min` the switch's
/// smallest block.
#[inline]
pub(crate) fn direct_with(min: usize, size: usize, align: usize) -> bool {
    size >= min && align <= GRANULE
}

/// Whether a block of `layout` goes to the system (the allocator asks; allocates nothing).
#[inline]
pub(crate) fn direct(layout: Layout) -> bool {
    direct_with(min(), layout.size(), layout.align())
}

/// The switch's smallest block in bytes, if it is on (never in diagnostics builds, whose
/// allocator is `copystat`'s and sends nothing here).
pub(crate) fn on() -> Option<usize> {
    if cfg!(feature = "diagnostics") {
        return None;
    }
    (min() != usize::MAX).then(min)
}

/// Blocks from the system alive, their bytes, blocks made since the start, and releases the
/// system refused.
pub(crate) fn live() -> [u64; 4] {
    [LIVE[0].load(Relaxed), LIVE[1].load(Relaxed), LIVE[2].load(Relaxed), REFUSED.load(Relaxed)]
}

/// `size` bytes of zero pages from the system, top-down; null if refused. Allocates nothing of the
/// global allocator's.
pub(crate) fn take(size: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
    const MEM_TOP_DOWN: u32 = 0x0010_0000;
    // SAFETY: a fresh region of our own.
    let at = unsafe { VirtualAlloc(std::ptr::null(), size, MEM_RESERVE | MEM_COMMIT | MEM_TOP_DOWN, PAGE_READWRITE) };
    if !at.is_null() {
        LIVE[0].fetch_add(1, Relaxed);
        LIVE[1].fetch_add(size as u64, Relaxed);
        LIVE[2].fetch_add(1, Relaxed);
    }
    at.cast()
}

/// Gives a block of `size` bytes from [`take`] back to the system; whether the system took it.
///
/// # Safety
/// `at` came from [`take`] with this `size`, is not given back yet, and is used no more.
pub(crate) unsafe fn give_back(at: *mut u8, size: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
    // SAFETY: the caller's contract: a whole reservation of ours.
    let released = unsafe { VirtualFree(at.cast(), 0, MEM_RELEASE) } != 0;
    if !released {
        REFUSED.fetch_add(1, Relaxed);
    }
    LIVE[0].fetch_sub(1, Relaxed);
    LIVE[1].fetch_sub(size as u64, Relaxed);
    released
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    #[test]
    fn the_switch_is_whole_mib_or_off() {
        assert_eq!(parse(&w("4")), 4 << 20);
        assert_eq!(parse(&w("1")), 1 << 20);
        assert_eq!(parse(&w("65536")), 65_536 << 20);
        for off in ["", "0", "-1", "4.5", " 4", "4 ", "65537", "999999", "x"] {
            assert_eq!(parse(&w(off)), usize::MAX, "{off:?}");
        }
    }

    #[test]
    fn only_big_blocks_the_granularity_aligns_go_direct() {
        let min = 4 << 20;
        assert!(direct_with(min, 4 << 20, 8));
        assert!(direct_with(min, 64 << 20, 64 << 10));
        assert!(!direct_with(min, (4 << 20) - 1, 8));
        assert!(!direct_with(min, 64 << 20, 128 << 10), "larger alignments stay with mimalloc");
        assert!(!direct_with(usize::MAX, usize::MAX - 1, 8), "off");
    }

    fn private_commit() -> u64 {
        crate::procmem::process_memory().1
    }

    /// The saving: a 256 MiB block written and freed. From the system, it is released at the
    /// free (the process's private commit is said before, made and after); through mimalloc,
    /// mimalloc's committed bytes after the free are said for comparison (its arenas keep the
    /// slices until a purge). And a block from the system reads zero and has nothing in memory
    /// before it is touched.
    #[test]
    fn a_freed_big_block_leaves_the_process_at_once() {
        const SIZE: usize = 256 << 20;
        let before = private_commit();
        let at = take(SIZE);
        assert!(!at.is_null());
        assert!(at as usize >= 1 << 40, "{at:p} above the console addresses");
        assert_eq!(at as usize % GRANULE, 0);
        // Measured before anything reads the block (a read brings a zero page in too).
        let untouched = crate::titlepages::resident_pages(at as usize, SIZE);
        // SAFETY: `SIZE` bytes of ours.
        let bytes = unsafe { std::slice::from_raw_parts_mut(at, SIZE) };
        assert!(bytes.iter().step_by(4096).all(|&b| b == 0), "zero pages");
        bytes.iter_mut().step_by(4096).for_each(|b| *b = 1);
        let made = private_commit();
        // SAFETY: from `take` with this size, used no more.
        let released = unsafe { give_back(at, SIZE) };
        let after = private_commit();

        let layout = Layout::from_size_align(SIZE, 64).unwrap();
        let m_before = crate::mipurge::stats().map_or(0, |s| s.committed);
        // SAFETY: a non-zero size.
        let old = unsafe { std::alloc::alloc(layout) };
        assert!(!old.is_null());
        // SAFETY: inside the block.
        (0..SIZE).step_by(4096).for_each(|o| unsafe { old.add(o).write_volatile(1) });
        // SAFETY: allocated just above with this layout.
        unsafe { std::alloc::dealloc(old, layout) };
        let m_after = crate::mipurge::stats().map_or(0, |s| s.committed);

        let mb = |b: u64| b >> 20;
        eprintln!(
            "heap direct fixture: 256 MiB block: from the system, private commit {} -> {} (made, written) -> {} MB (freed); \
             in memory before touching {} pages; through the global allocator, mimalloc committed {} -> {} MB after the free",
            mb(before),
            mb(made),
            mb(after),
            untouched,
            mb(m_before),
            mb(m_after)
        );
        // (The commit numbers are the whole process's, which tests running beside this one move
        // too: said, not asserted.)
        assert!(untouched <= SIZE / 4096 / 100, "untouched: {untouched} pages in memory");
        assert!(released, "the system took the block back at the free");
    }
}
