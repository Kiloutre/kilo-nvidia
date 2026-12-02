//! Our own Rust heap's live blocks, counted in release builds too
//! (`VICTORY_HEAP_COUNT=1`; off by default).
//!
//! The global allocator is mimalloc. Its arenas are 1 GiB private
//! reservations; in the 2026-12-01 page census (PID 28880) six of them
//! held 5.6 GiB committed and 3.2 GiB resident, of which about 2.6 GiB was
//! neither zero nor a copy of a title page. Nothing in a release build says
//! how much of that is blocks alive and how much mimalloc keeps for itself
//! (freed pages not decommitted yet, pages partly used). `copystat`'s
//! `Counting` says it, but only in diagnostics builds, which run otherwise.
//!
//! With the switch, every allocation and release adds to per-thread
//! counters by block size, and the `process memory:` line puts the live
//! bytes beside what the arenas have committed (`crate::procmem`). Off, an
//! allocation costs one relaxed load and a branch more than mimalloc's own.
//!
//! The switch is read from the process environment at the first allocation
//! (a live file cannot set it: counting must start before any block is
//! made, or releases of blocks never counted would take the sums below
//! their truth). Reading it allocates nothing.

use std::alloc::{GlobalAlloc, Layout};
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering::Relaxed};

/// Block size classes: under 4 KiB, to 64 KiB, to 1 MiB, to 16 MiB, larger.
pub(crate) const CLASSES: usize = 5;

/// Per-thread sets of counters, so threads do not share a cache line.
const BANKS: usize = 32;

/// One set: bytes by class, then blocks by class. A block made by one
/// thread and released by another takes one set below zero (wrapping): the
/// sum over all sets is right.
#[repr(align(64))]
pub(crate) struct Bank([AtomicU64; 2 * CLASSES]);

impl Bank {
    pub(crate) const fn new() -> Self {
        Bank([const { AtomicU64::new(0) }; 2 * CLASSES])
    }
}

static COUNTS: [Bank; BANKS] = [const { Bank::new() }; BANKS];

/// 0: the switch is not read yet, 1: off, 2: on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// The class a block of `size` bytes counts in.
pub(crate) fn class(size: usize) -> usize {
    match size {
        0..0x1000 => 0,
        0x1000..0x1_0000 => 1,
        0x1_0000..0x10_0000 => 2,
        0x10_0000..0x100_0000 => 3,
        _ => 4,
    }
}

/// Counts a block of `size` bytes made (`made`) or released, in `bank`.
#[inline]
pub(crate) fn count_in(bank: &Bank, size: usize, made: bool) {
    let c = class(size);
    if made {
        bank.0[c].fetch_add(size as u64, Relaxed);
        bank.0[CLASSES + c].fetch_add(1, Relaxed);
    } else {
        bank.0[c].fetch_sub(size as u64, Relaxed);
        bank.0[CLASSES + c].fetch_sub(1, Relaxed);
    }
}

/// The sums over `banks`: bytes by class, then blocks by class.
pub(crate) fn sum(banks: &[Bank]) -> [u64; 2 * CLASSES] {
    let mut out = [0u64; 2 * CLASSES];
    for b in banks {
        for (o, v) in out.iter_mut().zip(&b.0) {
            *o = o.wrapping_add(v.load(Relaxed));
        }
    }
    out
}

/// Whether the switch's value turns counting on: exactly `1`.
pub(crate) fn value_on(value: &[u16]) -> bool {
    value == [u16::from(b'1')]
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

const NAME: [u16; 19] = wide("VICTORY_HEAP_COUNT");

/// Whether `VICTORY_HEAP_COUNT=1` is in the process environment; allocates
/// nothing (the allocator asks).
fn switch_set() -> bool {
    use windows_sys::Win32::System::Environment::GetEnvironmentVariableW;
    let mut value = [0u16; 8];
    // SAFETY: a NUL-terminated name and a buffer of the length given.
    let n = unsafe { GetEnvironmentVariableW(NAME.as_ptr(), value.as_mut_ptr(), value.len() as u32) } as usize;
    // 0: not set; more than the buffer: too long to be "1".
    n < value.len() && value_on(&value[..n])
}

#[cold]
fn read_switch() -> bool {
    let on = switch_set();
    // The first to decide decides for all; a racing caller read the same
    // environment anyway.
    match STATE.compare_exchange(0, if on { 2 } else { 1 }, Relaxed, Relaxed) {
        Ok(_) => on,
        Err(was) => was == 2,
    }
}

#[inline]
fn on() -> bool {
    match STATE.load(Relaxed) {
        2 => true,
        1 => false,
        _ => read_switch(),
    }
}

/// This thread's set of counters (asked by the allocator: allocates nothing).
#[inline]
fn bank() -> usize {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    thread_local!(static MINE: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) });
    MINE.try_with(|mine| {
        if mine.get() == usize::MAX {
            mine.set(NEXT.fetch_add(1, Relaxed) % BANKS);
        }
        mine.get()
    })
    .unwrap_or(0)
}

#[inline]
fn count(size: usize, made: bool) {
    count_in(&COUNTS[bank()], size, made);
}

/// Our live blocks, if counted (`VICTORY_HEAP_COUNT=1`): bytes by class,
/// then blocks by class ([`class`]).
pub(crate) fn live() -> Option<[u64; 2 * CLASSES]> {
    (STATE.load(Relaxed) == 2).then(|| sum(&COUNTS))
}

/// The global allocator of release builds: mimalloc, with [`count`] beside
/// it while the switch is on, and the allocation sites sampled while
/// `VICTORY_HEAP_SITES=1` is (`crate::heapsites`).
pub(crate) struct Counted;

// SAFETY: every call goes to mimalloc unchanged, or, for a big block with
// `VICTORY_HEAP_DIRECT_MB` (`crate::heapdirect`), to a reservation of its own; which of the two is
// a function of the layout and of a switch read once at the first allocation, so a block always
// goes back where it came from. Counters and samples are kept beside, and allocate nothing of
// this allocator's. A recorded block is taken off before its memory is given back.
unsafe impl GlobalAlloc for Counted {
    #[inline]
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let at = if crate::heapdirect::direct(layout) {
            crate::heapdirect::take(layout.size())
        } else {
            // SAFETY: the caller's contract, passed on.
            unsafe { mimalloc::MiMalloc.alloc(layout) }
        };
        if !at.is_null() {
            if on() {
                count(layout.size(), true);
            }
            if crate::heapsites::on() {
                crate::heapsites::made(at, layout.size());
            }
        }
        at
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let at = if crate::heapdirect::direct(layout) {
            // The system's fresh pages are zero: nothing to write.
            crate::heapdirect::take(layout.size())
        } else {
            // SAFETY: the caller's contract, passed on.
            unsafe { mimalloc::MiMalloc.alloc_zeroed(layout) }
        };
        if !at.is_null() {
            if on() {
                count(layout.size(), true);
            }
            if crate::heapsites::on() {
                crate::heapsites::made(at, layout.size());
            }
        }
        at
    }

    #[inline]
    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        if on() {
            count(layout.size(), false);
        }
        if crate::heapsites::on() {
            crate::heapsites::released(at);
        }
        if crate::heapdirect::direct(layout) {
            // SAFETY: made by `alloc` or `alloc_zeroed` for this layout, so by `take` with its
            // size; the caller uses it no more.
            unsafe { crate::heapdirect::give_back(at, layout.size()) };
        } else {
            // SAFETY: the caller's contract, passed on.
            unsafe { mimalloc::MiMalloc.dealloc(at, layout) };
        }
    }

    #[inline]
    unsafe fn realloc(&self, at: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        // SAFETY: `realloc`'s contract: `size`, rounded up to `layout.align()`, does not overflow
        // `isize`.
        let new_layout = unsafe { Layout::from_size_align_unchecked(size, layout.align()) };
        if crate::heapdirect::direct(layout) || crate::heapdirect::direct(new_layout) {
            // A big block on either side: a new block, the bytes copied, the old one given back
            // (each counted and sampled by `alloc` and `dealloc`).
            // SAFETY: the caller's contract: a non-zero size.
            let moved = unsafe { self.alloc(new_layout) };
            if !moved.is_null() {
                // SAFETY: both blocks hold at least the bytes copied and do not overlap.
                unsafe { std::ptr::copy_nonoverlapping(at, moved, layout.size().min(size)) };
                // SAFETY: the caller's block, with its layout, used no more.
                unsafe { self.dealloc(at, layout) };
            }
            return moved;
        }
        // Taken off first (the block may move, and its old address be given out again); if
        // mimalloc refuses, the old block lives on unrecorded.
        let sites = crate::heapsites::on();
        if sites {
            crate::heapsites::released(at);
        }
        // SAFETY: the caller's contract, passed on.
        let moved = unsafe { mimalloc::MiMalloc.realloc(at, layout, size) };
        if !moved.is_null() {
            if on() {
                count(layout.size(), false);
                count(size, true);
            }
            if sites {
                crate::heapsites::made(moved, size);
            }
        }
        moved
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_count_in_their_size_class() {
        assert_eq!(class(0), 0);
        assert_eq!(class(4095), 0);
        assert_eq!(class(4096), 1);
        assert_eq!(class(65535), 1);
        assert_eq!(class(65536), 2);
        assert_eq!(class((1 << 20) - 1), 2);
        assert_eq!(class(1 << 20), 3);
        assert_eq!(class((16 << 20) - 1), 3);
        assert_eq!(class(16 << 20), 4);
        assert_eq!(class(usize::MAX), 4);
    }

    /// A block made on one thread's set and released on another's leaves
    /// both sets wrong and the sum right.
    #[test]
    fn sums_are_right_across_sets() {
        let banks = [Bank::new(), Bank::new(), Bank::new()];
        count_in(&banks[0], 100, true);
        count_in(&banks[0], 8 << 20, true);
        count_in(&banks[1], 32 << 20, true);
        count_in(&banks[2], 100, false);
        count_in(&banks[2], 32 << 20, false);
        let s = sum(&banks);
        assert_eq!(s[..CLASSES], [0, 0, 0, 8 << 20, 0]);
        assert_eq!(s[CLASSES..], [0, 0, 0, 1, 0]);
        assert!(banks[2].0[0].load(Relaxed) > u64::MAX / 2, "one set below zero, wrapped");
    }

    #[test]
    fn only_exactly_one_turns_it_on() {
        let w = |s: &str| s.encode_utf16().collect::<Vec<u16>>();
        assert!(value_on(&w("1")));
        for off in ["", "0", "10", " 1", "yes", "true"] {
            assert!(!value_on(&w(off)), "{off:?}");
        }
    }

    #[test]
    fn the_name_is_wide_and_ends_in_nul() {
        let name: String = char::decode_utf16(NAME[..18].iter().copied()).map(|c| c.unwrap()).collect();
        assert_eq!(name, "VICTORY_HEAP_COUNT");
        assert_eq!(NAME[18], 0);
    }

    /// In this test process the switch is whatever the environment says;
    /// either way the allocator answers and, if counting, a live block shows.
    /// (Diagnostics builds put `copystat`'s allocator in front instead.)
    #[cfg(not(feature = "diagnostics"))]
    #[test]
    fn the_allocator_counts_when_on_and_answers_either_way() {
        let block = std::hint::black_box(vec![7u8; 20 << 20]);
        match live() {
            Some(l) => {
                assert!(((20 << 20)..u64::MAX / 2).contains(&l[4]), "{l:?}");
                assert!(l[CLASSES + 4] >= 1);
            }
            None => assert_ne!(STATE.load(Relaxed), 0, "decided at the first allocation"),
        }
        drop(block);
    }
}
