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
//! pool shared by all lists ([`Spares`]), moves its steps in, and sets its own
//! small buffer aside; at the reset the big buffer goes back to the pool and
//! the small one is the list's again. Big buffers come in size classes:
//! each twice the one below, from twice the list's own. A recording that
//! fills its buffer moves to the next class, a pooled one if there is one,
//! else a new one, and the full one goes back to the pool; nothing grows in
//! place. So a recording only ever takes a buffer of the class it needs: a
//! medium one never takes a heavy one's (which a pool handing out its
//! largest, then one handing out the best fit of a range of sizes, drifted
//! to: reviews 3 to 5). Big buffers are held by
//! the recordings that need them and by the pool, not by every list. The
//! steps' order and contents do not change, and no buffer is made or freed in
//! a steady frame: a buffer is made only when the pool has none, and the pool
//! frees only the buffers no recording took for a whole [`Policy::window`],
//! plus the longest pooled past its ceiling ([`Policy::most`]) and anything
//! too large ([`Policy::largest`]). So the pool follows the recordings
//! actually in flight (unknown before Bench) instead of a fixed size: a fixed
//! size smaller than they need would free buffers at every frame's quiet
//! moment and make them again at its busy one. The host's once-a-second
//! sweep does the same trim when nothing is given back (the heavy recordings
//! stopped), and under memory pressure with a window of half a second
//! ([`Spares::tick`]).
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
    /// [`Buffer::bytes`] of one `factor` times its capacity (0 if it has
    /// none).
    fn scaled(&self, factor: usize) -> usize;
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
    fn scaled(&self, factor: usize) -> usize {
        self.bytes().saturating_mul(factor)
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
    fn scaled(&self, factor: usize) -> usize {
        // The buckets scale, not the group's tail: `factor` times
        // `bytes() - 16` would miss a set of exactly `factor` times the
        // buckets by 16 bytes.
        match self.bytes() {
            0 => 0,
            b => (b - 16).saturating_mul(factor).saturating_add(16),
        }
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

/// The window under memory pressure ([`Spares::tick`]): under the host's
/// sweep's period (a second, give or take), so each sweep frees what no
/// recording took since the one before. Even then only buffers no recording
/// took for that long go, so a steady frame, which takes all of them, still
/// makes none again.
pub(crate) const PRESSED_WINDOW: Duration = Duration::from_millis(500);

/// The policies for the switch's value, or `None` (off): exactly `0` (on by
/// default since the s19 test window; so `off` or `no` are on). A number from 2 is
/// the steps' pool's ceiling in MiB (16 to 4096), the ranges' being 3/8 of
/// it; any other value is the default ceiling ([`STEPS_MOST_MIB`]).
pub(crate) fn policies(value: Option<&str>) -> Option<Policies> {
    let value = value.unwrap_or("1");
    if value == "0" {
        return None;
    }
    let mib = match value.trim().parse::<usize>() {
        Ok(n) if n >= 2 => n.clamp(16, 4096),
        _ => STEPS_MOST_MIB,
    };
    Some(Policies {
        // 512 steps (28 KiB) of a list's own: most lists of a frame record
        // fewer.
        steps: Policy { small: 32 << 10, most: mib * MIB, largest: 16 * MIB, window: IDLE_WINDOW },
        // 512 buckets (12.5 KiB): 448 ranges.
        ranges: Policy { small: 16 << 10, most: mib * 3 / 8 * MIB, largest: (mib * 3 / 8).min(8) * MIB, window: IDLE_WINDOW },
    })
}

/// Counts of a pool, for the memory line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Counts {
    /// Buffers in the pool, and their bytes.
    pub(crate) pooled: usize,
    pub(crate) pooled_bytes: usize,
    /// Bytes of big buffers lists hold (taken or made, not given back yet):
    /// with the pooled bytes, what the switch costs.
    pub(crate) lent: usize,
    /// Since the start: buffers taken from the pool; made because it had
    /// none of the class asked; given back; freed (pool past its ceiling, or
    /// too large); trimmed (untaken for a whole window).
    pub(crate) taken: u64,
    pub(crate) made: u64,
    pub(crate) given: u64,
    pub(crate) freed: u64,
    pub(crate) trimmed: u64,
}

/// Big buffers no list holds, empty, ready for the next recording that
/// outgrows its own, each with the time it came back.
pub(crate) struct Spares<B> {
    kept: Vec<(B, Instant)>,
    counts: Counts,
}

impl<B: Buffer> Spares<B> {
    pub(crate) const fn new() -> Self {
        Spares {
            kept: Vec::new(),
            counts: Counts { pooled: 0, pooled_bytes: 0, lent: 0, taken: 0, made: 0, given: 0, freed: 0, trimmed: 0 },
        }
    }

    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) fn counts(&self) -> Counts {
        self.counts
    }

    /// The smallest pooled buffer of `want` to `most` bytes, of those the
    /// latest back (so the same buffers go round and the others age out).
    /// A recording takes a buffer of about its own size, not the largest:
    /// the pool holds buffers of the sizes the recordings in flight reach,
    /// not all of the largest.
    pub(crate) fn take(&mut self, want: usize, most: usize) -> Option<B> {
        let at = (0..self.kept.len())
            .filter(|&i| (want..=most).contains(&self.kept[i].0.bytes()))
            .min_by_key(|&i| (self.kept[i].0.bytes(), std::cmp::Reverse(self.kept[i].1)))?;
        let (buffer, _) = self.kept.swap_remove(at);
        self.counts.pooled -= 1;
        self.counts.pooled_bytes -= buffer.bytes();
        self.counts.taken += 1;
        Some(buffer)
    }

    /// Removes the pooled buffer at `at`, into `freed`.
    fn remove(&mut self, at: usize, freed: &mut Vec<B>) {
        let (gone, _) = self.kept.swap_remove(at);
        self.counts.pooled -= 1;
        self.counts.pooled_bytes -= gone.bytes();
        freed.push(gone);
    }

    /// Pools `buffer`, emptied, at time `now`, and gives back what is to be
    /// freed: it if it is larger than [`Policy::largest`]; every buffer
    /// pooled for a whole [`Policy::window`]; and the longest pooled while
    /// the pool holds more than [`Policy::most`]. (Freed by the caller,
    /// outside the pool's lock.)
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
            self.kept.push((buffer, now));
            self.counts.pooled += 1;
            self.counts.pooled_bytes += bytes;
        }
        self.trim(policy.window, now, &mut freed);
        while self.counts.pooled_bytes > policy.most {
            let Some(at) = (0..self.kept.len()).min_by_key(|&i| self.kept[i].1) else { break };
            self.remove(at, &mut freed);
            self.counts.freed += 1;
        }
        freed
    }

    /// Frees, into `freed`, every buffer no recording took for `window`.
    fn trim(&mut self, window: Duration, now: Instant, freed: &mut Vec<B>) {
        let mut at = 0;
        while at < self.kept.len() {
            if now.saturating_duration_since(self.kept[at].1) >= window {
                self.remove(at, freed);
                self.counts.trimmed += 1;
            } else {
                at += 1;
            }
        }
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
        self.trim(window, now, &mut freed);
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
    /// The bytes counted in [`Counts::lent`] for the big buffer in use (0
    /// when it is the list's own).
    lent: usize,
}

impl<B: Buffer> Kept<B> {
    /// Before an element is added (with the switch), when the buffer in use
    /// is full: a recording about to grow its own buffer past
    /// [`Policy::small`], or filling a big one, moves to the next size class
    /// (exactly twice as large): a pooled one if there is one, else a new
    /// one; a full big one goes back to the pool.
    #[inline]
    pub(crate) fn before_add(&mut self, spares: &Mutex<Spares<B>>, policy: &Policy) {
        self.before_add_at(spares, policy, Instant::now);
    }

    /// [`Kept::before_add`] with a clock, read only when a buffer goes back
    /// to the pool.
    #[inline]
    pub(crate) fn before_add_at(&mut self, spares: &Mutex<Spares<B>>, policy: &Policy, now: impl FnOnce() -> Instant) {
        if self.now.full() {
            self.outgrow(spares, policy, now);
        }
    }

    #[cold]
    fn outgrow(&mut self, spares: &Mutex<Spares<B>>, policy: &Policy, now: impl FnOnce() -> Instant) {
        let pooled = self.own.is_some();
        // The list's own: room to grow within `small`; or already past it,
        // grown by a splice or an extend: set aside, it would be the list's
        // own over the reset. It grows as it is, and goes to the pool at the
        // reset.
        if !pooled {
            let bytes = self.now.bytes();
            if bytes * 2 <= policy.small || bytes > policy.small {
                return;
            }
        }
        // Exactly the next class: a medium recording does not take a heavy
        // one's buffer, which the heavy one would then miss and make again.
        let want = self.now.scaled(2);
        let taken = {
            let mut spares = lock(spares);
            let taken = spares.take(want, want);
            if taken.is_none() {
                spares.counts.made += 1;
            }
            spares.counts.lent = spares.counts.lent.saturating_sub(self.lent) + want;
            taken
        };
        self.lent = want;
        let mut big = taken.unwrap_or_else(|| self.now.larger());
        big.absorb(&mut self.now);
        let full = std::mem::replace(&mut self.now, big);
        if pooled {
            let at = now();
            let freed = lock(spares).give(full, policy, at);
            drop(freed);
        } else {
            self.own = Some(full);
        }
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
        let lent = std::mem::take(&mut self.lent);
        let given = match self.own.take() {
            Some(own) => Some(std::mem::replace(&mut self.now, own)),
            None if self.now.bytes() > policy.small => Some(std::mem::take(&mut self.now)),
            None => None,
        };
        if let Some(buffer) = given {
            let at = now();
            let freed = {
                let mut spares = lock(spares);
                spares.counts.lent = spares.counts.lent.saturating_sub(lent);
                spares.give(buffer, policy, at)
            };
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
        record_at(kept, spares, policy, n, Instant::now());
    }

    fn record_at(kept: &mut Kept<Steps>, spares: &Mutex<Spares<Steps>>, policy: &Policy, n: usize, now: Instant) {
        for i in 0..n {
            kept.before_add_at(spares, policy, || now);
            kept.now.push([i as u64; 7]);
        }
    }

    #[test]
    fn the_switch_reads_off_on_and_a_size() {
        // Off only with `0`; unset is on (the default since the s19 test window).
        assert_eq!(policies(Some("0")), None);
        let on = policies(Some("1")).unwrap();
        assert_eq!(policies(None), Some(on));
        for default in ["", "yes", "true", "off", "-3", " 0 ", "00"] {
            assert_eq!(policies(Some(default)), Some(on), "{default:?}");
        }
        assert_eq!(on.steps.most, STEPS_MOST_MIB * MIB);
        assert_eq!((on.steps.window, on.ranges.window), (IDLE_WINDOW, IDLE_WINDOW));
        assert_eq!(on.ranges.most, STEPS_MOST_MIB * 3 / 8 * MIB);
        assert!(on.steps.small < on.steps.largest && on.steps.largest <= on.steps.most);
        assert_eq!(policies(Some(" 200 ")).unwrap().steps.most, 200 * MIB);
        assert_eq!(policies(Some("99999")).unwrap().steps.most, 4096 * MIB);
        // Small ceilings are raised to 16 MiB: none under `largest`, and
        // the ranges' not 0.
        let low = policies(Some("2")).unwrap();
        assert_eq!((low.steps.most, low.ranges.most), (16 * MIB, 6 * MIB));
        assert!(low.steps.largest <= low.steps.most && low.ranges.largest <= low.ranges.most);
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
        // It climbed through the classes (1,024 to 32,768 steps), each made
        // and given back when full, the last at the reset.
        assert_eq!((c.pooled, c.made, c.given, c.taken, c.freed, c.lent), (6, 6, 6, 0, 0, 0));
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
        // 10 big buffers, and one of each smaller class the recordings climb
        // through (5), all made in the first frame.
        assert_eq!((c.made, c.freed, c.pooled), (15, 0, 15), "{c:?}");
    }

    #[test]
    fn the_pool_frees_its_longest_pooled_past_its_most_and_any_too_large() {
        let policy = Policy { small: 1 << 10, most: 600 * 56, largest: 300 * 56, window: Duration::MAX };
        let mut spares = Spares::<Steps>::new();
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_millis(s);
        for (s, cap) in [(1, 200), (2, 100), (3, 300)] {
            assert!(spares.give(Vec::with_capacity(cap), &policy, at(s)).is_empty());
        }
        // 600 steps pooled, the most; 250 more: the longest pooled go first,
        // 200 (then the pool is at 650, still past it) and 100.
        let freed = spares.give(Vec::with_capacity(250), &policy, at(4));
        assert_eq!(freed.iter().map(Vec::capacity).collect::<Vec<_>>(), [200, 100]);
        assert_eq!(spares.counts().pooled_bytes, 550 * 56);
        let freed = spares.give(Vec::with_capacity(301), &policy, at(5));
        assert_eq!(freed.len(), 1, "larger than `largest`");
        let c = spares.counts();
        assert_eq!((c.pooled, c.pooled_bytes, c.freed, c.given), (2, 550 * 56, 3, 5));
    }

    #[test]
    fn a_recording_takes_the_smallest_buffer_large_enough_the_latest_back() {
        let policy = Policy { small: 1 << 10, most: 1 << 30, largest: 1 << 30, window: Duration::MAX };
        let mut spares = Spares::<Steps>::new();
        let t0 = Instant::now();
        let at = |s: u64| t0 + Duration::from_millis(s);
        for (s, cap) in [(1, 1000), (2, 4000), (3, 1000), (4, 16000)] {
            let mut v = Vec::with_capacity(cap);
            v.push([s; 7]); // marks it (emptied when pooled)
            assert!(spares.give(v, &policy, at(s)).is_empty());
        }
        let cap = |b: Option<Steps>| b.map(|b| b.capacity());
        // At least 3000 steps' bytes: the 4000, not the largest.
        assert_eq!(cap(spares.take(3000 * 56, usize::MAX)), Some(4000));
        // Two of 1000: the one back last (at 3 ms) first.
        let first = spares.take(500 * 56, usize::MAX).unwrap();
        assert_eq!(first.capacity(), 1000);
        spares.kept.iter().for_each(|(b, t)| assert!(b.capacity() != 1000 || *t == at(1)));
        // None in the range: nothing, not the largest.
        assert_eq!(cap(spares.take(2000 * 56, 8000 * 56)), None);
        assert_eq!(cap(spares.take(99_000 * 56, usize::MAX)), None);
        assert_eq!(cap(spares.take(2000 * 56, 99_000 * 56)), Some(16000));
        assert_eq!(cap(spares.take(0, usize::MAX)), Some(1000));
        assert!(spares.take(0, usize::MAX).is_none());
        let c = spares.counts();
        assert_eq!((c.pooled, c.pooled_bytes, c.taken, c.given), (0, 0, 4, 4));
    }

    #[test]
    fn a_pooled_buffer_is_given_empty() {
        let policy = Policy { small: 0, most: MIB, largest: MIB, window: Duration::MAX };
        let mut spares = Spares::<Steps>::new();
        let mut full = Vec::with_capacity(64);
        full.extend((0..64).map(|i| [i; 7]));
        assert!(spares.give(full, &policy, Instant::now()).is_empty());
        let back = spares.take(0, usize::MAX).unwrap();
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
        // One set of each class (1,024 to 16,384 buckets), made in the first
        // round and taken in the next two.
        assert_eq!((c.made, c.taken, c.pooled, c.freed), (5, 10, 5, 0), "{c:?}");
        // 10,000 keys: 16,384 buckets of 25 bytes, and each class below.
        assert_eq!(c.pooled_bytes, [1_024, 2_048, 4_096, 8_192, 16_384].map(|b| b * 25 + 16).iter().sum::<usize>());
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
        // It is of no class (a splice reserves exactly), so recordings do not
        // take it: they climb through the classes, and it goes after a window.
        record(&mut kept, &spares, &policy, 5_000);
        let c = spares.lock().unwrap().counts();
        assert_eq!((c.taken, c.made), (0, 4), "{c:?}");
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
        // As many made as the most heavy lists of a frame, and one of each
        // smaller class they climb through, then taken from the pool.
        assert!(counts.made <= peak + 5, "{counts:?}, peak {peak}");
        assert_eq!(counts.lent, 0);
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
                record_at(list, &spares, policy, n, now);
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
        // 100 big ones and one of each smaller class they climb through (5).
        assert_eq!((c.made, c.freed, c.trimmed, c.pooled), (105, 0, 0, 105), "{c:?}");
        // Made in the first frame only: twice as many frames make no more.
        let longer = frames(&steps_policy(), 100, 20_000, 60, |_| 100);
        assert_eq!((longer.made, longer.freed), (c.made, 0), "{longer:?}");
    }

    #[test]
    fn a_burst_s_buffers_go_after_a_window_unused_and_steady_ones_stay() {
        // 50 heavy lists for 5 frames (a second each), then 10 a frame: the
        // 40 the steady frames never take go after a whole window (10 s)
        // unused, the 10 stay; nothing is made again.
        let policy = steps_policy();
        let c = frames(&policy, 50, 5_000, 40, |frame| if frame < 5 { 50 } else { 10 });
        // (And one of each smaller class they climb through (3), kept.)
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (53, 40, 0, 13), "{c:?}");
        let longer = frames(&policy, 50, 5_000, 80, |frame| if frame < 5 { 50 } else { 10 });
        assert_eq!((longer.made, longer.trimmed, longer.pooled), (53, 40, 13), "{longer:?}");
        // A pool every frame drains to nothing frees nothing, however long.
        let c = frames(&policy, 10, 5_000, 60, |_| 10);
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (13, 0, 0, 13), "{c:?}");
    }

    #[test]
    fn the_sweep_empties_a_pool_nothing_is_given_back_to() {
        // 20 heavy lists for 5 frames (a second each), then none (a menu)
        // for 30 s. Without the sweep the pool keeps all 20 for good: only a
        // buffer given back trims it. With it they go after a window unused.
        let policy = steps_policy();
        let heavy = |frame| if frame < 5 { 20 } else { 0 };
        let c = frames(&policy, 20, 5_000, 35, heavy);
        // (20 big ones, and one of each smaller class climbed through.)
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (23, 0, 0, 23), "{c:?}");
        let c = ticked(&policy, 20, 5_000, 35, heavy, |_| Some(false));
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (23, 23, 0, 0), "{c:?}");
        // Steady frames that take every buffer lose none to the sweep.
        let c = ticked(&policy, 10, 5_000, 60, |_| 10, |_| Some(false));
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (13, 0, 0, 13), "{c:?}");
    }

    #[test]
    fn under_pressure_the_sweep_frees_only_the_last_second_s_surplus() {
        // A burst of 50, then 10 a frame, the sweep under pressure every
        // frame: the 40 go at once, not a window later, and the 10 the
        // frames take stay, made once.
        let policy = steps_policy();
        let heavy = |frame| if frame < 5 { 50 } else { 10 };
        let c = ticked(&policy, 50, 5_000, 7, heavy, |_| Some(true));
        // (And one of each smaller class they climb through, kept.)
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (53, 40, 0, 13), "{c:?}");
        let c = ticked(&policy, 50, 5_000, 60, heavy, |_| Some(true));
        assert_eq!((c.made, c.trimmed, c.freed, c.pooled), (53, 40, 0, 13), "{c:?}");
        // Without pressure the same 7 frames keep them (the window is 10 s).
        let c = ticked(&policy, 50, 5_000, 7, heavy, |_| Some(false));
        assert_eq!((c.made, c.trimmed, c.pooled), (53, 0, 53), "{c:?}");
    }

    /// `frames` frames, 16 ms apart: `sizes(frame, seed)` gives each
    /// recording's steps, all recorded, then all lists reset (in a shuffled
    /// order). The pool's counts after the warm-up (`warm` frames) and at the
    /// end, and the most bytes it held after a frame's resets.
    fn mixed(frames: usize, warm: usize, sizes: impl Fn(usize, &mut u64) -> Vec<usize>) -> (Counts, Counts, usize) {
        let spares = Mutex::new(Spares::new());
        let policy = steps_policy();
        let t0 = Instant::now();
        let mut lists: Vec<Kept<Steps>> = Vec::new();
        let (mut seed, mut warmed, mut most) = (7u64, Counts::default(), 0);
        for frame in 0..frames {
            let now = t0 + Duration::from_millis(16 * frame as u64);
            let sizes = sizes(frame, &mut seed);
            lists.resize_with(lists.len().max(sizes.len()), Kept::default);
            for (list, &n) in lists.iter_mut().zip(&sizes) {
                record_at(list, &spares, &policy, n, now);
                assert_eq!(list.now.len(), n);
            }
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let by = (seed >> 40) as usize % lists.len().max(1);
            lists.rotate_left(by);
            for list in &mut lists {
                list.reset_at(&spares, &policy, || now);
            }
            let c = spares.lock().unwrap().counts();
            most = most.max(c.pooled_bytes);
            if frame + 1 == warm {
                warmed = c;
            }
        }
        (warmed, spares.lock().unwrap().counts(), most)
    }

    #[test]
    fn many_medium_recordings_take_medium_buffers_and_make_no_churn() {
        // The review's case: 150 recordings of 700 steps and 10 of 30,000 a
        // frame. A pool handing out its largest held 146 buffers of ~1.8 MB
        // at its 256 MiB ceiling and made and freed ~5 a frame.
        let (warmed, end, most) = mixed(300, 10, |_, _| {
            let mut v = vec![700; 150];
            v.extend([30_000; 10]);
            v
        });
        println!("150 x 700 + 10 x 30k steps a frame, 300 frames: most pooled {} MiB; {end:?}", most / MIB);
        assert_eq!((end.made, end.freed, end.trimmed), (warmed.made, 0, 0), "{warmed:?} {end:?}");
        assert!(most < 64 * MIB, "pooled {most}");
        // Random sizes and a random number of heavy ones a frame.
        let (warmed, end, most) = mixed(600, 100, |_, seed| {
            (0..200)
                .map(|_| {
                    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    match (*seed >> 33) % 100 {
                        0..5 => 15_000 + (*seed >> 20) as usize % 15_000,
                        5..40 => 513 + (*seed >> 20) as usize % 4_000,
                        _ => (*seed >> 20) as usize % 512,
                    }
                })
                .collect()
        });
        println!("200 random recordings a frame, 600 frames: most pooled {} MiB; after 100 {warmed:?}; end {end:?}", most / MIB);
        assert_eq!(end.freed, 0, "{end:?}");
        // New extremes of the random sizes still make a few.
        let after = end.made - warmed.made;
        assert!(after <= warmed.made / 10, "made after the warm-up: {warmed:?} {end:?}");
        assert!(most < 128 * MIB, "pooled {most}");
    }

    #[test]
    fn a_full_pooled_set_moves_once_to_the_next_class_on_repeated_keys() {
        let spares = Mutex::new(Spares::new());
        let policy = policies(Some("1")).unwrap().ranges;
        let mut kept = Kept::<Ranges>::default();
        let mut key = 0;
        // Past `small`: a pooled set, filled to its capacity.
        while !(kept.own.is_some() && kept.now.full()) {
            kept.before_add(&spares, &policy);
            kept.now.insert((key, 0, 0));
            key += 1;
        }
        let before = spares.lock().unwrap().counts();
        let bytes = kept.now.bytes();
        // Keys already in it: std's `insert` makes room first, so the full
        // set moves once to the next class (made: the pool has none), with
        // every key kept, and then has room.
        for _ in 0..1000 {
            kept.before_add(&spares, &policy);
            kept.now.insert((0, 0, 0));
        }
        let c = spares.lock().unwrap().counts();
        assert_eq!((c.made, c.taken, c.given), (before.made + 1, before.taken, before.given + 1), "{before:?} {c:?}");
        assert_eq!(kept.now.bytes(), (bytes - 16) * 2 + 16);
        assert_eq!(c.lent, kept.now.bytes());
        assert!(!kept.now.full());
        assert_eq!(kept.now.len(), key);
        assert!((0..key).all(|k| kept.now.contains(&(k, 0, 0))));
    }

    /// As [`mixed`], with the recordings of `group` lists at a time
    /// interleaved step by step (lists recording at once, on several
    /// threads), the sizes shuffled among the lists each frame.
    fn interleaved(frames: usize, warm: usize, group: usize, sizes: &[usize]) -> (Counts, Counts, usize) {
        let spares = Mutex::new(Spares::new());
        let policy = steps_policy();
        let t0 = Instant::now();
        let mut lists: Vec<(Kept<Steps>, usize)> = (0..sizes.len()).map(|_| Default::default()).collect();
        let (mut seed, mut warmed, mut most) = (7u64, Counts::default(), 0);
        let mut sizes = sizes.to_vec();
        for frame in 0..frames {
            let now = t0 + Duration::from_millis(16 * frame as u64);
            for k in (1..sizes.len()).rev() {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                sizes.swap(k, (seed >> 33) as usize % (k + 1));
            }
            for (list, &n) in lists.iter_mut().zip(&sizes) {
                list.1 = n;
            }
            for chunk in lists.chunks_mut(group) {
                let longest = chunk.iter().map(|l| l.1).max().unwrap_or(0);
                for i in 0..longest {
                    for (list, n) in chunk.iter_mut() {
                        if i < *n {
                            list.before_add_at(&spares, &policy, || now);
                            list.now.push([i as u64; 7]);
                        }
                    }
                }
            }
            for (list, n) in &lists {
                assert_eq!(list.now.len(), *n);
                assert!(list.now.iter().enumerate().all(|(i, s)| s[0] == i as u64));
            }
            for (list, _) in &mut lists {
                list.reset_at(&spares, &policy, || now);
            }
            let c = spares.lock().unwrap().counts();
            most = most.max(c.pooled_bytes);
            if frame + 1 == warm {
                warmed = c;
            }
        }
        (warmed, spares.lock().unwrap().counts(), most)
    }

    #[test]
    fn lists_recording_at_once_make_no_churn() {
        // The second review's case: 150 x 700 + 10 x 30,000 steps a frame,
        // recorded 1, 8, 16 or all 160 at once. Before the first take was
        // bounded, all at once drifted to the 256 MiB ceiling and made,
        // freed and grew buffers every frame.
        let mut sizes = vec![700; 150];
        sizes.extend([30_000; 10]);
        for group in [1, 8, 16, 160] {
            let (warmed, end, most) = interleaved(300, 20, group, &sizes);
            println!("{group} at once: most pooled {} MiB; after the warm-up {warmed:?}; end {end:?}", most / MIB);
            // A new most of lists at once in a class makes one more, rarely.
            assert_eq!((end.freed, end.trimmed), (0, 0), "{group}");
            assert!(end.made - warmed.made <= 8, "{group}: {warmed:?} {end:?}");
            assert!(most < 48 * MIB, "{group} at once: pooled {most}");
        }
    }

    #[test]
    fn medium_recordings_past_the_first_class_take_no_heavy_buffer() {
        // Review 5's case: mediums of 1,100 to 2,000 steps fill the first
        // class (1,024) and, when the refill took any buffer at least 4x as
        // large, took the heavy ones' 1.8 MB buffers; the pool sat at its
        // 256 MiB ceiling, making, growing and freeing ~10 + 50 + 10 a frame.
        for med in [700, 1_100, 1_500, 2_000, 3_000, 5_000] {
            let (warmed, end, most) = mixed(300, 50, |_, _| {
                let mut v = vec![med; 150];
                v.extend([30_000; 10]);
                v
            });
            println!("150 x {med} + 10 x 30k, sequential: most pooled {} MiB; after the warm-up {warmed:?}; end {end:?}", most / MIB);
            assert_eq!((end.made, end.freed, end.trimmed, end.lent), (warmed.made, 0, 0, 0), "{med}");
            // The mediums' own class (150 x 2 x their size at most) and the
            // heavy ones' climb.
            assert!(most < 150 * 2 * med * 56 + 32 * MIB, "{med}: pooled {} MiB", most / MIB);
        }
    }

    #[test]
    fn medium_sets_past_the_first_class_take_no_heavy_set() {
        // Review 5's ranges case: 150 sets of 1,200 or 1,700 keys and 10 of
        // 28,000 a frame pinned the ranges' pool at its 96 MiB ceiling.
        let policy = policies(Some("1")).unwrap().ranges;
        for med in [600usize, 1_200, 1_700] {
            let spares = Mutex::new(Spares::new());
            let t0 = Instant::now();
            let mut sizes = vec![med; 150];
            sizes.extend([28_000; 10]);
            let mut lists: Vec<Kept<Ranges>> = (0..sizes.len()).map(|_| Kept::default()).collect();
            let (mut seed, mut warmed, mut most) = (7u64, Counts::default(), 0);
            for frame in 0..300 {
                let now = t0 + Duration::from_millis(16 * frame as u64);
                for k in (1..sizes.len()).rev() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    sizes.swap(k, (seed >> 33) as usize % (k + 1));
                }
                for (list, &n) in lists.iter_mut().zip(&sizes) {
                    for key in 0..n {
                        list.before_add_at(&spares, &policy, || now);
                        list.now.insert((key, 0, 0));
                    }
                }
                for list in &mut lists {
                    list.reset_at(&spares, &policy, || now);
                }
                let c = spares.lock().unwrap().counts();
                most = most.max(c.pooled_bytes);
                if frame == 49 {
                    warmed = c;
                }
            }
            let end = spares.lock().unwrap().counts();
            println!("ranges, 150 x {med} + 10 x 28k: most pooled {} KiB; after the warm-up {warmed:?}; end {end:?}", most >> 10);
            assert_eq!((end.made, end.freed, end.trimmed, end.lent), (warmed.made, 0, 0, 0), "{med}");
            assert!(most < 24 * MIB, "{med}: pooled {most}");
        }
    }

    #[test]
    fn lent_is_what_lists_hold_of_big_buffers() {
        // Lists still holding their big buffers (their work in flight): the
        // pool's `lent` is what they hold past their own.
        let spares = Mutex::new(Spares::new());
        let policy = steps_policy();
        let mut lists: Vec<Kept<Steps>> = (0..20).map(|_| Kept::default()).collect();
        for (i, list) in lists.iter_mut().enumerate() {
            record(list, &spares, &policy, 300 + i * 1_500);
        }
        let held: usize = lists.iter().map(|l| if l.own.is_some() { l.now.bytes() } else { 0 }).sum();
        assert!(held > 0);
        assert_eq!(spares.lock().unwrap().counts().lent, held);
        for list in &mut lists {
            list.reset(&spares, &policy);
        }
        assert_eq!(spares.lock().unwrap().counts().lent, 0);
    }

    #[test]
    fn range_sets_take_sets_of_their_size_and_make_no_churn() {
        // The second review's case: a set of exactly twice the buckets was 16
        // bytes short of twice `bytes()`, so medium recordings took heavy
        // ones' sets and the ranges' pool drifted to its ceiling.
        let policy = policies(Some("1")).unwrap().ranges;
        for heavy in [6_000, 14_000, 28_000] {
            let spares = Mutex::new(Spares::new());
            let t0 = Instant::now();
            let mut sizes = vec![600; 150];
            sizes.extend([heavy; 10]);
            let mut lists: Vec<Kept<Ranges>> = (0..sizes.len()).map(|_| Kept::default()).collect();
            let (mut seed, mut warmed, mut most) = (7u64, Counts::default(), 0);
            for frame in 0..300 {
                let now = t0 + Duration::from_millis(16 * frame as u64);
                for k in (1..sizes.len()).rev() {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    sizes.swap(k, (seed >> 33) as usize % (k + 1));
                }
                for (list, &n) in lists.iter_mut().zip(&sizes) {
                    for key in 0..n {
                        list.before_add_at(&spares, &policy, || now);
                        list.now.insert((key, 0, 0));
                    }
                    assert_eq!(list.now.len(), n);
                }
                for list in &mut lists {
                    list.reset_at(&spares, &policy, || now);
                }
                let c = spares.lock().unwrap().counts();
                most = most.max(c.pooled_bytes);
                if frame == 19 {
                    warmed = c;
                }
            }
            let end = spares.lock().unwrap().counts();
            println!("ranges, 150 x 600 + 10 x {heavy}: most pooled {} KiB; after the warm-up {warmed:?}; end {end:?}", most >> 10);
            assert_eq!((end.made, end.freed, end.trimmed), (warmed.made, 0, 0), "{heavy}");
            assert!(most < 16 * MIB, "{heavy}: pooled {most}");
        }
    }
}
