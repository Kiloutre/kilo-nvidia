//! The deferred-work buffers of host lists over a reset (`VICTORY_DEFLIST_POOL=1`).
//!
//! A host list's `Deferred::copies` (a `Vec<Step>`, 56 bytes a step) and its
//! `refreshed` set (24-byte keys, 25 bytes a bucket) are cleared at every reset
//! and keep their capacity: the most the list ever recorded. Host lists go
//! round: a title's list gets one from the idle pool (`crate::list::fresh_list`,
//! last in, first out, up to 512) at every submission, and gives it back once
//! it has run. Each list in turn serves light and heavy title lists, so each
//! ends up with the capacity of the heaviest recording it ever served (some
//! 20,000 steps: up to 1.3 MB, and 400 KB of set), whether it is recording,
//! idle, or held by a light list. Shift 17 H1 counted ~0.97 GB of them.
//!
//! With the switch a list keeps at most a small buffer of its own over a reset
//! ([`Policy::small`]). A recording that outgrows it takes a big buffer from a
//! pool shared by all lists ([`Spares`], the largest there), moves its steps
//! in, and sets its own small buffer aside; at the reset the big buffer goes
//! back to the pool and the small one is the list's again. Big buffers are
//! held by the recordings that need them and by the pool, not by every list.
//! The steps' order and contents do not change, and no buffer is made or freed
//! in a steady frame: a buffer is made only when the pool has none, and the
//! pool frees only the buffers no recording took for a whole
//! [`Policy::window`] (its low-water mark: what the busiest moment of the
//! window left unused), plus anything past its ceiling ([`Policy::most`]) or
//! too large ([`Policy::largest`]). So the pool follows the number of heavy
//! recordings actually in flight (unknown before Bench) instead of a fixed
//! size: a fixed size smaller than that number would free buffers at every
//! frame's quiet moment and make them again at its busy one. The host's
//! once-a-second sweep does the same trim when nothing is given back (the
//! heavy recordings stopped), and under memory pressure with a window of a
//! second ([`Spares::tick`]).
//!
//! Pure `std` (tests: `rustc --edition 2024 --test deflist.rs`).

use std::collections::HashSet;
use std::hash::{BuildHasher, Hash};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

const MIB: usize = 1 << 20;

/// A collection whose capacity outlives its contents.
pub(crate) trait Buffer: Default {
    /// Heap bytes of its capacity (an estimate for sets).
    fn bytes(&self) -> usize;
    /// Whether adding one more element makes it grow.
    fn full(&self) -> bool;
    /// Empties it; the capacity stays.
    fn empty(&mut self);
    /// A new, empty one with twice its capacity (what its growth would make).
    fn larger(&self) -> Self;
    /// Moves every element of `from` in (`from` is left empty, with its
    /// capacity).
    fn absorb(&mut self, from: &mut Self);
}

impl<T> Buffer for Vec<T> {
    fn bytes(&self) -> usize {
        self.capacity() * size_of::<T>()
    }
    fn full(&self) -> bool {
        self.len() == self.capacity()
    }
    fn empty(&mut self) {
        self.clear();
    }
    fn larger(&self) -> Self {
        Vec::with_capacity((self.capacity() * 2).max(4))
    }
    fn absorb(&mut self, from: &mut Self) {
        self.append(from);
    }
}

impl<K: Eq + Hash, S: BuildHasher + Default> Buffer for HashSet<K, S> {
    fn bytes(&self) -> usize {
        // hashbrown: `capacity` is 7/8 of the buckets (all but one under
        // eight); a bucket is a key and a control byte, plus a group's tail.
        let capacity = self.capacity();
        let buckets = match capacity {
            0 => return 0,
            c if c < 8 => c + 1,
            c => c / 7 * 8,
        };
        buckets * (size_of::<K>() + 1) + 16
    }
    fn full(&self) -> bool {
        self.len() >= self.capacity()
    }
    fn empty(&mut self) {
        self.clear();
    }
    fn larger(&self) -> Self {
        HashSet::with_capacity_and_hasher((self.capacity() * 2).max(4), S::default())
    }
    fn absorb(&mut self, from: &mut Self) {
        self.extend(from.drain());
    }
}

/// How much a kind of buffer is kept, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policy {
    /// The most a list keeps of its own over a reset: a recording that would
    /// grow past it takes a pooled buffer.
    pub(crate) small: usize,
    /// The most the pool keeps, all its buffers together (a ceiling: the
    /// pool normally holds what [`Policy::window`] leaves it).
    pub(crate) most: usize,
    /// Buffers larger than this are not pooled but freed at the reset.
    pub(crate) largest: usize,
    /// Pooled buffers no recording took for this long are freed.
    pub(crate) window: Duration,
}

/// The policies of the two kinds: the steps (`Deferred::copies`) and the
/// refreshed ranges (`Deferred::refreshed`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Policies {
    pub(crate) steps: Policy,
    pub(crate) ranges: Policy,
}

/// The ceiling of the pool of steps with `VICTORY_DEFLIST_POOL=1`, in MiB
/// (the ranges' is 3/8 of it: 400 KB of set came with ~1.1 MB of steps in
/// shift 17 H1): ~190 big step buffers of 1.3 MB. The pool holds less, what
/// the recordings in flight need ([`IDLE_WINDOW`]).
pub(crate) const STEPS_MOST_MIB: usize = 256;

/// How long a pooled buffer may go untaken before it is freed
/// ([`Policy::window`]): longer than any frame or loading hitch, short enough
/// that a burst's buffers go soon after it.
pub(crate) const IDLE_WINDOW: Duration = Duration::from_secs(10);

/// The window under memory pressure ([`Spares::tick`]): the host's sweep's
/// period. Even then only buffers no recording took for that long go, so a
/// steady frame, which takes all of them, still makes none again.
pub(crate) const PRESSED_WINDOW: Duration = Duration::from_secs(1);

/// The policies for the switch's value, or `None` (off): unset, empty, `0`
/// or not a number. `1` is the default pool ([`STEPS_MOST_MIB`]); a larger
/// number is the steps' pool in MiB (to 4096), the ranges' being 3/8 of it.
pub(crate) fn policies(value: Option<&str>) -> Option<Policies> {
    let n: usize = value?.trim().parse().ok()?;
    let mib = match n {
        0 => return None,
        1 => STEPS_MOST_MIB,
        n => n.min(4096),
    };
    Some(Policies {
        // 512 steps (28 KiB) of a list's own: most lists of a frame record
        // fewer.
        steps: Policy { small: 32 << 10, most: mib * MIB, largest: 16 * MIB, window: IDLE_WINDOW },
        // 512 buckets (12.5 KiB): 448 ranges.
        ranges: Policy { small: 16 << 10, most: mib * 3 / 8 * MIB, largest: 8 * MIB, window: IDLE_WINDOW },
    })
}

/// Counts of a pool, for the memory line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Buffers in the pool, and their bytes.
    pub(crate) pooled: usize,
    pub(crate) pooled_bytes: usize,
    /// Since the start: buffers taken from the pool; made because it had
    /// none; given back; freed (pool past its ceiling, or too large);
    /// trimmed (untaken for a whole window).
    pub(crate) taken: u64,
    pub(crate) made: u64,
    pub(crate) given: u64,
    pub(crate) freed: u64,
    pub(crate) trimmed: u64,
}

/// Big buffers no list holds, empty, ready for the next recording that
/// outgrows its own.
pub(crate) struct Spares<B> {
    kept: Vec<B>,
    counts: Counts,
    /// The fewest buffers pooled since the window began (`since`): that many
    /// were not taken in it.
    low: usize,
    since: Option<Instant>,
}

impl<B: Buffer> Spares<B> {
    pub(crate) const fn new() -> Self {
        Spares {
            kept: Vec::new(),
            counts: Counts { pooled: 0, pooled_bytes: 0, taken: 0, made: 0, given: 0, freed: 0, trimmed: 0 },
            low: 0,
            since: None,
        }
    }

    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) fn counts(&self) -> Counts {
        self.counts
    }

    /// The largest buffer pooled (the fewest growths after it).
    pub(crate) fn take(&mut self) -> Option<B> {
        let at = (0..self.kept.len()).max_by_key(|&i| self.kept[i].bytes())?;
        let buffer = self.kept.swap_remove(at);
        self.counts.pooled -= 1;
        self.counts.pooled_bytes -= buffer.bytes();
        self.counts.taken += 1;
        self.low = self.low.min(self.kept.len());
        Some(buffer)
    }

    /// Removes the smallest pooled buffer, into `freed`.
    fn free_smallest(&mut self, freed: &mut Vec<B>) -> bool {
        let Some(at) = (0..self.kept.len()).min_by_key(|&i| self.kept[i].bytes()) else { return false };
        let gone = self.kept.swap_remove(at);
        self.counts.pooled -= 1;
        self.counts.pooled_bytes -= gone.bytes();
        freed.push(gone);
        true
    }

    /// Pools `buffer`, emptied, at time `now`, and gives back what is to be
    /// freed: it if it is larger than [`Policy::largest`]; once a
    /// [`Policy::window`] has passed, as many of the smallest buffers as
    /// stayed pooled through all of it; and the smallest while the pool holds
    /// more than [`Policy::most`]. (Freed by the caller, outside the pool's
    /// lock.)
    #[must_use]
    pub(crate) fn give(&mut self, mut buffer: B, policy: &Policy, now: Instant) -> Vec<B> {
        buffer.empty();
        let bytes = buffer.bytes();
        self.counts.given += 1;
        let mut freed = Vec::new();
        if bytes > policy.largest || bytes > policy.most {
            self.counts.freed += 1;
            freed.push(buffer);
        } else {
            self.kept.push(buffer);
            self.counts.pooled += 1;
            self.counts.pooled_bytes += bytes;
        }
        if self.since.is_none() {
            self.since = Some(now);
            self.low = self.kept.len();
        }
        self.trim_due(policy.window, now, &mut freed);
        while self.counts.pooled_bytes > policy.most && self.free_smallest(&mut freed) {
            self.counts.freed += 1;
        }
        self.low = self.low.min(self.kept.len());
        freed
    }

    /// Once `window` has passed since the window began: frees as many of the
    /// smallest buffers as stayed pooled through all of it, into `freed`, and
    /// begins the next window.
    fn trim_due(&mut self, window: Duration, now: Instant, freed: &mut Vec<B>) {
        let Some(since) = self.since else { return };
        if now.saturating_duration_since(since) < window {
            return;
        }
        // The smallest go: `take` hands out the largest, so the smallest are
        // the ones the window did not need.
        for _ in 0..self.low {
            if !self.free_smallest(freed) {
                break;
            }
            self.counts.trimmed += 1;
        }
        self.since = Some(now);
        self.low = self.kept.len();
    }

    /// From a periodic task (the host's sweep, once a second): the trim
    /// [`Spares::give`] does, for a pool nothing is given back to (the heavy
    /// recordings stopped: a menu, a loading screen), whose buffers would
    /// otherwise stay; under memory pressure (`pressed`) with
    /// [`PRESSED_WINDOW`] instead of [`Policy::window`]. Gives back what is
    /// to be freed, outside the pool's lock.
    #[must_use]
    pub(crate) fn tick(&mut self, policy: &Policy, now: Instant, pressed: bool) -> Vec<B> {
        let mut freed = Vec::new();
        let window = if pressed { policy.window.min(PRESSED_WINDOW) } else { policy.window };
        self.trim_due(window, now, &mut freed);
        freed
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// A list's buffer of one kind: the one in use (`now`) and, while that is a
/// pooled one, the list's own small one set aside.
#[derive(Default)]
pub(crate) struct Kept<B> {
    pub(crate) now: B,
    own: Option<B>,
}

impl<B: Buffer> Kept<B> {
    /// Before an element is added (with the switch): a recording about to
    /// grow its own buffer past [`Policy::small`] moves to a pooled one, or
    /// to a new one twice as large if the pool has none.
    #[inline]
    pub(crate) fn before_add(&mut self, spares: &Mutex<Spares<B>>, policy: &Policy) {
        if self.own.is_none() && self.now.full() {
            self.outgrow(spares, policy);
        }
    }

    #[cold]
    fn outgrow(&mut self, spares: &Mutex<Spares<B>>, policy: &Policy) {
        // Room to grow within `small`; or already past it, grown by a splice
        // or an extend: set aside, it would be the list's own over the
        // reset. It grows as it is, and goes to the pool at the reset.
        if self.now.bytes() * 2 <= policy.small || self.now.bytes() > policy.small {
            return;
        }
        let taken = {
            let mut spares = lock(spares);
            let taken = spares.take();
            if taken.is_none() {
                spares.counts.made += 1;
            }
            taken
        };
        let mut big = taken.unwrap_or_else(|| self.now.larger());
        big.absorb(&mut self.now);
        self.own = Some(std::mem::replace(&mut self.now, big));
    }

    /// At the list's reset: empties it; a pooled buffer goes back to the pool
    /// and the list's own small one is used again; a buffer of its own grown
    /// past [`Policy::small`] some other way goes to the pool too.
    pub(crate) fn reset(&mut self, spares: &Mutex<Spares<B>>, policy: &Policy) {
        self.reset_at(spares, policy, Instant::now);
    }

    /// [`Kept::reset`] with a clock, read only when a buffer goes to the pool.
    pub(crate) fn reset_at(&mut self, spares: &Mutex<Spares<B>>, policy: &Policy, now: impl FnOnce() -> Instant) {
        self.now.empty();
        let given = match self.own.take() {
            Some(own) => Some(std::mem::replace(&mut self.now, own)),
            None if self.now.bytes() > policy.small => Some(std::mem::take(&mut self.now)),
            None => None,
        };
        if let Some(buffer) = given {
            let at = now();
            let freed = lock(spares).give(buffer, policy, at);
            drop(freed);
        }
    }

    /// Heap bytes it holds (in use and set aside).
    pub(crate) fn bytes(&self) -> usize {
        self.now.bytes() + self.own.as_ref().map_or(0, Buffer::bytes)
    }
}

/// Bytes of deferred buffers host lists held at their last reset (steps,
/// ranges): what a list keeps while it waits or records, whatever the
/// switch. Updated at each reset and drop ([`retally`]).
pub(crate) static KEPT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Moves `gauge` from the list's last count `was` to `now`.
pub(crate) fn retally(gauge: &AtomicU64, was: &mut usize, now: usize) {
    if now >= *was {
        gauge.fetch_add((now - *was) as u64, Relaxed);
    } else {
        gauge.fetch_sub((*was - now) as u64, Relaxed);
    }
    *was = now;
}

#[cfg(test)]
mod tests {
    use super::*;

    type Steps = Vec<[u64; 7]>; // 56 bytes, as a `Step`
    type Ranges = HashSet<(usize, usize, usize)>;

    fn steps_policy() -> Policy {
        policies(Some("1")).unwrap().steps
    }

    fn record(kept: &mut Kept<Steps>, spares: &Mutex<Spares<Steps>>, policy: &Policy, n: usize) {
        for i in 0..n {
            kept.before_add(spares, policy);
            kept.now.push([i as u64; 7]);
        }
    }

    #[test]
    fn the_switch_reads_off_on_and_a_size() {
        for off in [None, Some(""), Some("0"), Some("no"), Some("-3")] {
            assert_eq!(policies(off), None, "{off:?}");
        }
        let on = policies(Some("1")).unwrap();
        assert_eq!(on.steps.most, STEPS_MOST_MIB * MIB);
        assert_eq!((on.steps.window, on.ranges.window), (IDLE_WINDOW, IDLE_WINDOW));
        assert_eq!(on.ranges.most, STEPS_MOST_MIB * 3 / 8 * MIB);
        assert!(on.steps.small < on.steps.largest && on.steps.largest <= on.steps.most);
        assert_eq!(policies(Some(" 200 ")).unwrap().steps.most, 200 * MIB);
        assert_eq!(policies(Some("99999")).unwrap().steps.most, 4096 * MIB);
    }

    #[test]
    fn a_light_list_keeps_its_own_buffer_and_pools_nothing() {
        let spares = Mutex::new(Spares::new());
        let policy = steps_policy();
        let mut kept = Kept::<Steps>::default();
        for _ in 0..10 {
            record(&mut kept, &spares, &policy, 300);
            assert_eq!(kept.now.len(), 300);
            let at = kept.now.as_ptr();
            kept.reset(&spares, &policy);
            assert!(kept.now.is_empty());
            assert_eq!(kept.now.as_ptr(), at, "the same buffer, not made again");
            assert!(kept.bytes() <= policy.small);
        }
        assert_eq!(spares.lock().unwrap().counts(), Counts::default());
    }

    #[test]
    fn a_heavy_recording_keeps_its_steps_in_order_and_gives_the_big_buffer_back() {
        let spares = Mutex::new(Spares::new());
        let policy = steps_policy();
        let mut kept = Kept::<Steps>::default();
        record(&mut kept, &spares, &policy, 20_000);
        assert_eq!(kept.now.len(), 20_000);
        assert!(kept.now.iter().enumerate().all(|(i, s)| s[0] == i as u64 && s[6] == i as u64));
        assert!(kept.now.bytes() > policy.small);
        kept.reset(&spares, &policy);
        assert!(kept.now.is_empty());
        assert!(kept.bytes() <= policy.small, "kept {} over the reset", kept.bytes());
        let c = spares.lock().unwrap().counts();
        assert_eq!((c.pooled, c.made, c.given, c.taken, c.freed), (1, 1, 1, 0, 0));
        assert!(c.pooled_bytes >= 20_000 * 56);
    }

    #[test]
    fn a_steady_frame_makes_and_frees_no_buffer() {
        // Ten heavy lists a frame, through a pool, frame after frame: after
        // the first frame every big buffer comes from the pool.
        let spares = Mutex::new(Spares::new());
        let policy = steps_policy();
        let mut lists: Vec<Kept<Steps>> = (0..10).map(|_| Kept::default()).collect();
        let mut seen = std::collections::HashSet::new();
        for frame in 0..20 {
            for list in &mut lists {
                record(list, &spares, &policy, 20_000);
                if frame > 0 {
                    assert!(seen.contains(&(list.now.as_ptr() as usize)), "frame {frame}: a new buffer");
                }
                seen.insert(list.now.as_ptr() as usize);
            }
            for list in &mut lists {
                list.reset(&spares, &policy);
            }
        }
        let c = spares.lock().unwrap().counts();
        assert_eq!((c.made, c.freed, c.pooled), (10, 0, 10));
        assert_eq!(c.taken, 190);
    }

    #[test]
    fn the_pool_frees_its_smallest_past_its_most_and_any_too_large() {
        let policy = Policy { small: 1 << 10, most: 600 * 56, largest: 300 * 56, window: Duration::MAX };
        let mut spares = Spares::<Steps>::new();
        let now = Instant::now();
        for cap in [100, 200, 300] {
            assert!(spares.give(Vec::with_capacity(cap), &policy, now).is_empty());
        }
        // 600 steps pooled, the most; 250 more: the smallest go, 100 then 200.
        let freed = spares.give(Vec::with_capacity(250), &policy, now);
        assert_eq!(freed.iter().map(Vec::capacity).collect::<Vec<_>>(), [100, 200]);
        assert_eq!(spares.counts().pooled_bytes, 550 * 56);
        let freed = spares.give(Vec::with_capacity(301), &policy, now);
        assert_eq!(freed.len(), 1, "larger than `largest`");
        assert_eq!(spares.take().map(|b| b.capacity()), Some(300), "the largest first");
        assert_eq!(spares.take().map(|b| b.capacity()), Some(250));
        assert!(spares.take().is_none());
        let c = spares.counts();
        assert_eq!((c.pooled, c.pooled_bytes, c.freed, c.taken, c.given), (0, 0, 3, 2, 5));
    }

    #[test]
    fn a_pooled_buffer_is_given_empty() {
        let policy = Policy { small: 0, most: MIB, largest: MIB, window: Duration::MAX };
        let mut spares = Spares::<Steps>::new();
        let mut full = Vec::with_capacity(64);
        full.extend((0..64).map(|i| [i; 7]));
        assert!(spares.give(full, &policy, Instant::now()).is_empty());
        let back = spares.take().unwrap();
        assert!(back.is_empty() && back.capacity() == 64);
    }

    #[test]
    fn ranges_move_to_a_pooled_set_with_every_key() {
        let spares = Mutex::new(Spares::new());
        let policy = policies(Some("1")).unwrap().ranges;
        let mut kept = Kept::<Ranges>::default();
        for round in 0..3 {
            for i in 0..10_000usize {
                kept.before_add(&spares, &policy);
                assert!(kept.now.insert((round, i, i * 2)));
                // A range asked again is not added again.
                kept.before_add(&spares, &policy);
                assert!(!kept.now.insert((round, i, i * 2)));
            }
            assert_eq!(kept.now.len(), 10_000);
            assert!((0..10_000).all(|i| kept.now.contains(&(round, i, i * 2))));
            kept.reset(&spares, &policy);
            assert!(kept.now.is_empty());
            assert!(kept.bytes() <= policy.small, "round {round}: kept {}", kept.bytes());
        }
        let c = spares.lock().unwrap().counts();
        assert_eq!((c.made, c.taken, c.pooled, c.freed), (1, 2, 1, 0));
        // 10,000 keys: 16,384 buckets of 25 bytes.
        assert_eq!(c.pooled_bytes, 16_384 * 25 + 16);
    }

    #[test]
    fn a_buffer_grown_without_the_pool_goes_to_it_at_the_reset() {
        // `splice`/`extend` grow the buffer past `small` without `before_add`.
        let spares = Mutex::new(Spares::new());
        let policy = steps_policy();
        let mut kept = Kept::<Steps>::default();
        kept.now.extend((0..5_000).map(|i| [i; 7]));
        kept.reset(&spares, &policy);
        assert_eq!(kept.bytes(), 0);
        assert_eq!(spares.lock().unwrap().counts().pooled, 1);
        // The next heavy recording takes it.
        record(&mut kept, &spares, &policy, 5_000);
        assert_eq!(spares.lock().unwrap().counts().taken, 1);
    }

    #[test]
    fn a_buffer_grown_without_the_pool_is_not_kept_when_pushes_follow() {
        // A splice grows the list's own buffer past `small` (to exactly its
        // length, so it is full), then the recording goes on. The buffer
        // must not become the list's own, kept over the reset.
        let spares = Mutex::new(Spares::new());
        let policy = steps_policy();
        let mut kept = Kept::<Steps>::default();
        kept.now.extend((0..5_000).map(|i| [i; 7]));
        assert!(kept.now.full());
        record(&mut kept, &spares, &policy, 100);
        assert_eq!(kept.now.len(), 5_100);
        assert!(kept.now[..5_000].iter().enumerate().all(|(i, s)| s[0] == i as u64));
        kept.reset(&spares, &policy);
        assert!(kept.bytes() <= policy.small, "kept {} over the reset", kept.bytes());
        let c = spares.lock().unwrap().counts();
        assert_eq!((c.pooled, c.given), (1, 1), "{c:?}");
    }

    #[test]
    fn lists_going_round_hold_little_over_their_resets() {
        // The ratchet: 600 lists taken last in, first out (as the idle pool),
        // 100 recorded a frame, about 10 of them heavy (20,000 steps)
        // wherever they fall. Without the pool every list that ever served a heavy
        // recording keeps ~1.3 MB; with it, lists keep their small buffers
        // and the big ones are pooled.
        let run = |pool: bool| -> (usize, Counts, u64) {
            let spares = Mutex::new(Spares::new());
            let policy = steps_policy();
            let mut idle: Vec<Kept<Steps>> = (0..600).map(|_| Kept::default()).collect();
            let mut seed = 7u64;
            let mut peak = 0;
            for _frame in 0..200 {
                let mut heavy = 0;
                let mut busy: Vec<Kept<Steps>> = (0..100).map(|_| idle.pop().unwrap()).collect();
                for (i, list) in busy.iter_mut().enumerate() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let n = if i % 10 == (seed >> 60) as usize % 10 {
                        heavy += 1;
                        20_000
                    } else {
                        200 + (seed >> 52) as usize % 300
                    };
                    for s in 0..n {
                        if pool {
                            list.before_add(&spares, &policy);
                        }
                        list.now.push([s as u64; 7]);
                    }
                }
                for mut list in busy.into_iter().rev() {
                    if pool {
                        list.reset(&spares, &policy);
                    } else {
                        list.now.clear();
                    }
                    idle.push(list);
                }
                peak = peak.max(heavy);
                // Rotate, as flights land out of step with the title's lists.
                idle.rotate_left(37);
            }
            (idle.iter().map(Kept::bytes).sum(), spares.lock().unwrap().counts(), peak)
        };
        let (without, _, _) = run(false);
        let (with, counts, peak) = run(true);
        let held = with + counts.pooled_bytes;
        println!(
            "600 lists, 200 frames: held without the pool {} MiB; with it {} MiB (lists {} + pool {}); {counts:?}",
            without / MIB,
            held / MIB,
            with / MIB,
            counts.pooled_bytes / MIB
        );
        assert!(without > 300 * MIB, "without: {} MiB", without / MIB);
        assert!(held < 80 * MIB, "with: {} MiB (lists {} + pool {})", held / MIB, with / MIB, counts.pooled_bytes / MIB);
        // As many made as the most heavy lists of a frame, then taken from
        // the pool.
        assert_eq!(counts.made, peak);
        assert!(counts.taken > 1500);
        assert_eq!(counts.freed, 0);
    }

    /// `frames` frames, a second apart on a made-up clock: `heavy(frame)`
    /// lists record `n` steps each, then all are reset. The pool's counts.
    fn frames(policy: &Policy, lists: usize, n: usize, count: usize, heavy: impl Fn(usize) -> usize) -> Counts {
        ticked(policy, lists, n, count, heavy, |_| None)
    }

    /// [`frames`], with the sweep's [`Spares::tick`] after each frame's
    /// resets when `tick(frame)` is `Some(pressed)`.
    fn ticked(
        policy: &Policy,
        lists: usize,
        n: usize,
        count: usize,
        heavy: impl Fn(usize) -> usize,
        tick: impl Fn(usize) -> Option<bool>,
    ) -> Counts {
        let spares = Mutex::new(Spares::new());
        let t0 = Instant::now();
        let mut all: Vec<Kept<Steps>> = (0..lists).map(|_| Kept::default()).collect();
        for frame in 0..count {
            let now = t0 + Duration::from_secs(frame as u64);
            for list in &mut all[..heavy(frame)] {
                record(list, &spares, policy, n);
            }
            for list in &mut all {
                list.reset_at(&spares, policy, || now);
            }
            if let Some(pressed) = tick(frame) {
                let freed = spares.lock().unwrap().tick(policy, now, pressed);
                drop(freed);
            }
        }
        spares.lock().unwrap().counts()
    }

    #[test]
    fn more_heavy_recordings_in_flight_than_a_fixed_pool_holds_make_no_churn() {
        // 100 heavy recordings at once, ~1.8 MB of steps each: ~180 MB, more
        // than a fixed 64 MiB pool. With a fixed size, every frame's resets
        // overfill the pool, which frees, and the next frame makes them again.
        let fixed = Policy { most: 64 * MIB, window: Duration::MAX, ..steps_policy() };
        let c = frames(&fixed, 100, 20_000, 30, |_| 100);
        println!("fixed 64 MiB, 100 heavy a frame, 30 frames: {c:?}");
        assert!(c.made > 100 * 10 && c.freed > 100 * 10, "fixed 64 MiB: {c:?}");
        // The default: made once, kept while every one is taken each frame.
        let c = frames(&steps_policy(), 100, 20_000, 30, |_| 100);
        println!("default (256 MiB ceiling, 10 s window), same: {c:?}");
        assert_eq!((c.made, c.freed, c.trimmed, c.pooled), (100, 0, 0, 100), "{c:?}");
        assert_eq!(c.taken, 100 * 29);
    }

    #[test]
    fn a_burst_s_buffers_go_after_a_window_unused_and_steady_ones_stay() {
        // 50 heavy lists for 5 frames (a second each), then 10 a frame: the
        // 40 the steady frames never take go after a whole window (10 s)
        // unused, the 10 stay; nothing is made again.
        let policy = steps_policy();
        let c = frames(&policy, 50, 5_000, 40, |frame| if frame < 5 { 50 } else { 10 });
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (50, 40, 0, 10), "{c:?}");
        // A pool every frame drains to nothing frees nothing, however long.
        let c = frames(&policy, 10, 5_000, 60, |_| 10);
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (10, 0, 0, 10), "{c:?}");
    }

    #[test]
    fn the_sweep_empties_a_pool_nothing_is_given_back_to() {
        // 20 heavy lists for 5 frames (a second each), then none (a menu)
        // for 30 s. Without the sweep the pool keeps all 20 for good: only a
        // buffer given back trims it. With it they go after a window unused.
        let policy = steps_policy();
        let heavy = |frame| if frame < 5 { 20 } else { 0 };
        let c = frames(&policy, 20, 5_000, 35, heavy);
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (20, 0, 0, 20), "{c:?}");
        let c = ticked(&policy, 20, 5_000, 35, heavy, |_| Some(false));
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (20, 20, 0, 0), "{c:?}");
        // Steady frames that take every buffer lose none to the sweep.
        let c = ticked(&policy, 10, 5_000, 60, |_| 10, |_| Some(false));
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (10, 0, 0, 10), "{c:?}");
    }

    #[test]
    fn under_pressure_the_sweep_frees_only_the_last_second_s_surplus() {
        // A burst of 50, then 10 a frame, the sweep under pressure every
        // frame: the 40 go at once, not a window later, and the 10 the
        // frames take stay, made once.
        let policy = steps_policy();
        let heavy = |frame| if frame < 5 { 50 } else { 10 };
        let c = ticked(&policy, 50, 5_000, 7, heavy, |_| Some(true));
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (50, 40, 0, 10), "{c:?}");
        let c = ticked(&policy, 50, 5_000, 60, heavy, |_| Some(true));
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (50, 40, 0, 10), "{c:?}");
        // Without pressure the same 7 frames keep them (the window is 10 s).
        let c = ticked(&policy, 50, 5_000, 7, heavy, |_| Some(false));
        assert_eq!((c.made, c.trimmed, c.pooled), (50, 0, 50), "{c:?}");
    }
}
