//! Refreshes a list leaves out as it records, because they lie within one it noted already
//! (`VICTORY_COVERED_REFRESH`, on unless `=0` since landing5, live; read once a recording, at its
//! first refresh).
//!
//! A list notes a refresh of a host copy for each range its draws use, and left out only an
//! exact repeat. In the world some 35,600 refresh steps a frame were noted, and 22,600 of them
//! lay within a range of the same copy noted before ([`super::refresh_steps`]): each a step kept
//! with its copy, and walked three times at the submission.
//!
//! Left out is a range within one range of the same copy noted since the list last wrote title
//! memory (as the exact repeats, `Deferred::title_written`) and since it last noted a shader
//! write of that copy. Nothing else is told apart by it: the covering step stands earlier in the
//! same list, and no step between the two ends a copy's span. Behind a shader write of the copy
//! the step is kept (the refresh is made around what the shaders write there), but for an exact
//! repeat, which is left out as before.

use super::ByCopy;

#[cfg(windows)]
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_COVERED_REFRESH")
}

/// The ranges noted of one copy, none within another: by their beginnings, and so by their ends.
#[derive(Default)]
struct Of {
    /// [`Noted::epoch`] the ranges are of; another: there are none.
    epoch: u64,
    /// The only range (most copies have one), if `more` is empty.
    one: (usize, usize),
    more: Vec<(usize, usize)>,
}

impl Of {
    /// Whether `[from, to)` is within a range; else it becomes one.
    fn within(&mut self, from: usize, to: usize) -> bool {
        if self.more.is_empty() {
            if self.one.0 <= from && to <= self.one.1 {
                return true;
            }
            if from <= self.one.0 && self.one.1 <= to {
                self.one = (from, to);
                return false;
            }
            self.more.extend([self.one.min((from, to)), self.one.max((from, to))]);
            return false;
        }
        // The last range that begins at or before it ends last of those.
        let mut at = self.more.partition_point(|r| r.0 <= from);
        if at > 0 && to <= self.more[at - 1].1 {
            return true;
        }
        // Those within it, which follow one another, are taken out.
        if at > 0 && self.more[at - 1].0 == from {
            at -= 1;
        }
        let end = at + self.more[at..].iter().take_while(|r| r.1 <= to).count();
        self.more.splice(at..end, [(from, to)]);
        false
    }
}

/// What a recording noted of refreshes, for [`Noted::leaves_out`].
#[derive(Default)]
pub(super) struct Noted {
    /// The switch, as of the recording's first refresh.
    on: Option<bool>,
    /// Counts the list's title writes (0 is no epoch of [`Of`]'s: `epoch + 1` is kept there).
    epoch: u64,
    copies: ByCopy<Of>,
    /// Refreshes left out in this recording ([`super::refresh_steps`]).
    pub(super) left_out: u64,
}

impl Noted {
    /// Whether the refresh of `[from, to)` of `copy` (an address), no exact repeat, is left out;
    /// `on` is asked once a recording.
    #[inline]
    pub(super) fn leaves_out(&mut self, copy: usize, from: usize, to: usize, on: impl FnOnce() -> bool) -> bool {
        if !*self.on.get_or_insert_with(on) {
            return false;
        }
        let epoch = self.epoch + 1;
        let of = self.copies.entry(copy).or_default();
        if of.epoch != epoch {
            of.epoch = epoch;
            of.one = (from, to);
            of.more.clear();
            return false;
        }
        let within = of.within(from, to);
        self.left_out += u64::from(within);
        within
    }

    /// A shader write of `copy` is noted: what comes behind it is noted anew.
    #[inline]
    pub(super) fn shaders_write(&mut self, copy: usize) {
        if !self.copies.is_empty()
            && let Some(of) = self.copies.get_mut(&copy)
        {
            of.epoch = 0;
        }
    }

    /// The list writes title memory.
    #[inline]
    pub(super) fn title_written(&mut self) {
        self.epoch += 1;
    }

    /// The list is reset. (The room of a recording with many copies is not kept.)
    pub(super) fn clear(&mut self) {
        const KEPT: usize = 256;
        if self.copies.capacity() > KEPT * 2 {
            self.copies = ByCopy::default();
        } else {
            self.copies.clear();
        }
        (self.on, self.epoch, self.left_out) = (None, 0, 0);
    }

    /// Tests: the switch, for the recording that begins.
    #[cfg(test)]
    pub(super) fn set(&mut self, on: bool) {
        self.on = Some(on);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Random(u64);

    impl Random {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as usize % n
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Op {
        Refresh(usize, usize, usize),
        Write(usize),
        Title,
        Reset,
    }

    /// The bytes of a copy some refresh of a stretch takes: a stretch ends where the list writes
    /// title memory, and for a copy also at a shader write of it.
    fn taken(ops: &[Op]) -> std::collections::BTreeMap<(usize, usize), Vec<bool>> {
        let mut out = std::collections::BTreeMap::new();
        let (mut stretch, mut of) = (0usize, [0usize; COPIES]);
        for op in ops {
            match *op {
                Op::Refresh(c, from, to) => {
                    let bytes = out.entry((c, stretch * 1_000_000 + of[c])).or_insert_with(|| vec![false; LEN]);
                    bytes[from..to].fill(true);
                }
                Op::Write(c) => of[c] += 1,
                Op::Title | Op::Reset => stretch += 1,
            }
        }
        out
    }

    const COPIES: usize = 5;
    const LEN: usize = 64;

    /// Random orders: what is left out is what a plain search over all ranges noted says, and the
    /// bytes refreshed between any two writes are the same ones.
    #[test]
    fn what_is_left_out_is_within_a_noted_range_and_the_same_bytes_are_refreshed() {
        let mut random = Random(0x9e37_79b9_7f4a_7c15);
        let mut noted = Noted::default();
        let (mut left, mut behind, mut title) = (0, 0, 0);
        for round in 0..3000 {
            noted.clear();
            let on = round % 5 != 0;
            let ops: Vec<Op> = (0..random.below(120))
                .map(|_| {
                    let c = random.below(COPIES);
                    match random.below(40) {
                        0 => Op::Title,
                        1..4 => Op::Write(c),
                        4 if round % 7 == 0 => Op::Reset,
                        _ => {
                            let from = random.below(LEN);
                            let most = if random.below(4) == 0 { LEN } else { 8 };
                            let len = 1 + random.below(most);
                            Op::Refresh(c, from, (from + len).min(LEN))
                        }
                    }
                })
                .collect();
            let mut kept = Vec::new();
            // Every range noted since the copy's last write or title write, the plain way; and the
            // same without the copy's writes.
            let (mut plain, mut unwritten): (Vec<Vec<(usize, usize)>>, Vec<Vec<(usize, usize)>>) =
                (vec![Vec::new(); COPIES], vec![Vec::new(); COPIES]);
            for &op in &ops {
                match op {
                    Op::Refresh(c, from, to) => {
                        let within = |of: &[(usize, usize)]| of.iter().any(|r| r.0 <= from && to <= r.1);
                        let out = noted.leaves_out(c + 1, from, to, || on);
                        assert_eq!(out, on && within(&plain[c]), "round {round}: {op:?} of {ops:?}");
                        left += usize::from(out);
                        behind += usize::from(!out && within(&unwritten[c]));
                        plain[c].push((from, to));
                        unwritten[c].push((from, to));
                        if !out {
                            kept.push(op);
                        }
                    }
                    Op::Write(c) => {
                        noted.shaders_write(c + 1);
                        plain[c].clear();
                        kept.push(op);
                    }
                    Op::Title => {
                        title += 1;
                        noted.title_written();
                        plain.iter_mut().chain(&mut unwritten).for_each(Vec::clear);
                        kept.push(op);
                    }
                    Op::Reset => {
                        noted.clear();
                        plain.iter_mut().chain(&mut unwritten).for_each(Vec::clear);
                        kept.push(op);
                    }
                }
            }
            assert_eq!(taken(&kept), taken(&ops), "round {round}");
        }
        assert!(left > 10_000 && behind > 1000 && title > 1000, "{left} {behind} {title}");
    }

    /// The switch is asked at the recording's first refresh, and not again before its end.
    #[test]
    fn the_switch_is_read_once_a_recording() {
        let mut noted = Noted::default();
        assert!(!noted.leaves_out(1, 0, 10, || true));
        assert!(noted.leaves_out(1, 2, 4, || false), "read once: on still");
        assert_eq!(noted.left_out, 1);
        noted.clear();
        assert!(!noted.leaves_out(1, 0, 10, || false));
        assert!(!noted.leaves_out(1, 2, 4, || true), "read once: off still");
        assert_eq!(noted.left_out, 0);
    }

    /// Ranges of a copy stay in order and none within another, whatever comes.
    #[test]
    fn a_range_takes_the_place_of_those_within_it() {
        let mut of = Of { epoch: 1, one: (10, 20), more: Vec::new() };
        assert!(!of.within(30, 40));
        assert!(!of.within(50, 60));
        assert_eq!(of.more, [(10, 20), (30, 40), (50, 60)]);
        assert!(!of.within(15, 35), "over two together, in neither");
        assert!(!of.within(30, 60));
        assert_eq!(of.more, [(10, 20), (15, 35), (30, 60)]);
        assert!(!of.within(10, 35));
        assert_eq!(of.more, [(10, 35), (30, 60)]);
        assert!(of.within(10, 35) && of.within(30, 30) && of.within(59, 60));
        assert!(!of.within(0, 100));
        assert_eq!(of.more, [(0, 100)]);
        assert!(of.within(99, 100) && !of.within(100, 101));
    }
}
