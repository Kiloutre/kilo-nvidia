//! What a submission's title writes make the refreshes behind them do again.
//!
//! The refreshes of a submission are made in front of its steps ([`super::Batch::refresh_front`]).
//! A step that writes title memory (a copy of the title's, one at its place) then has all of them
//! forgotten, and what is refreshed behind it goes over its copies once more, in a flush of its
//! own: some 25 a frame, 2.8-3.0 ms, while such a write is some 3.5 KB (runs s27, s31).
//!
//! Unless `VICTORY_TITLE_SPANS=0` (on by default since landing7; live, read once a submission) a title write has
//! only those refreshes made again that meet what it wrote ([`super::Batch::add`]). What it wrote
//! is noted where the write is made, joined copies as one, with the blocks of the title's other
//! views of those pages. All is forgotten as before where that cannot be said (a page of very many
//! views, `VICTORY_VIEW_GUARD=0`), behind a step of ours that may write anywhere, and for a
//! submission not refreshed in front.
//!
//! [`Behind`] counts how much of that the writes ask for (the frame line of
//! `super::refresh_parts_line`: diagnostics builds, and `VICTORY_QUEUE_GAPS=1`). Counts only.

use super::ByCopy;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(windows)]
pub(super) fn on() -> bool {
    crate::toggled!("VICTORY_TITLE_SPANS")
}

/// The hull of `[from, to)`'s intersections with `written`, if it meets any.
pub(super) fn hull(from: usize, to: usize, written: &[(usize, usize)]) -> Option<(usize, usize)> {
    written
        .iter()
        .map(|w| (w.0.max(from), w.1.min(to)))
        .filter(|w| w.0 < w.1)
        .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
}

/// Notes `[at, at + len)`, written by this submission's steps, into `written`, with the blocks of
/// the title's other views of its pages. `false`: where else it is seen cannot be said
/// ([`crate::watch::shown_beside`]), all of title memory counts as written.
#[cfg(windows)]
pub(super) fn note(written: &mut Vec<(usize, usize)>, at: usize, len: usize) -> bool {
    if len == 0 {
        return true;
    }
    written.push((at, at.saturating_add(len)));
    let Some(others) = crate::watch::shown_beside(at, len) else {
        return false;
    };
    written.extend(others.into_iter().map(|other| (other, other.saturating_add(crate::watch::PAGE))));
    true
}

/// Since the last frame line: title writes; flushes behind one that had refreshes to make, their
/// nanoseconds and their refreshes; refreshes behind one within what was refreshed in front and off every range
/// written, those that meet one, the bytes of their hulls, and those not refreshed in front.
static COUNT: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

const WRITES: usize = 0;
const FLUSHES: usize = 1;
const NS: usize = 2;
const OFF: usize = 3;
const MET: usize = 4;
const HULL: usize = 5;
const OTHER: usize = 6;
const FLUSHED: usize = 7;

/// A copy refreshed in front.
#[derive(Clone, Copy)]
struct Front {
    from: usize,
    to: usize,
    /// So many of the ranges written are accounted for.
    seen: usize,
    /// The title write it was last counted behind (as [`Behind::writes`]), and as what.
    behind: u64,
    as_what: usize,
}

/// The count over one submission. It follows what the front refreshed by itself, so that it says
/// the same whatever the submission forgets of it.
#[derive(Default)]
pub(super) struct Behind {
    /// Read once for the submission.
    pub(super) on: bool,
    /// Title writes so far.
    writes: u64,
    front: ByCopy<Front>,
    /// Copies not refreshed in front, and the title write they were last counted behind.
    others: ByCopy<u64>,
    /// The copy and range last counted.
    last: (usize, usize, usize),
    n: [u64; 8],
}

impl Behind {
    /// A step is about to write title memory, the refreshes pending done; `ahead`: what was
    /// refreshed in front.
    #[inline]
    pub(super) fn title_write(&mut self, ahead: impl Iterator<Item = (usize, usize, usize)>) {
        if !self.on {
            return;
        }
        if self.writes == 0 {
            let front = ahead.map(|(copy, from, to)| (copy, Front { from, to, seen: 0, behind: 0, as_what: OFF }));
            self.front.extend(front);
        }
        self.writes += 1;
        self.n[WRITES] += 1;
        self.last = (0, 0, 0);
    }

    /// It wrote where is not known: nothing of the front stands.
    pub(super) fn anywhere(&mut self) {
        self.front.clear();
        self.last = (0, 0, 0);
    }

    /// A refresh of `[from, to)` of `copy` is asked for, `written` the ranges written so far.
    /// (One copy counts once behind each title write.)
    #[inline]
    pub(super) fn refresh(&mut self, copy: usize, from: usize, to: usize, written: &[(usize, usize)]) {
        if self.writes == 0 || (self.last.0 == copy && self.last.1 <= from && to <= self.last.2) {
            return;
        }
        match self.front.get_mut(&copy) {
            Some(front) if front.from <= from && to <= front.to => {
                self.last = (copy, front.from, front.to);
                let met = hull(front.from, front.to, &written[front.seen..]);
                front.seen = written.len();
                if let Some((from, to)) = met {
                    self.n[HULL] += (to - from) as u64;
                }
                if std::mem::replace(&mut front.behind, self.writes) != self.writes {
                    front.as_what = if met.is_some() { MET } else { OFF };
                    self.n[front.as_what] += 1;
                }
            }
            // Partly not in front: refreshed whatever was written.
            Some(front) => {
                if std::mem::replace(&mut front.behind, self.writes) == self.writes {
                    if front.as_what == OFF {
                        self.n[OFF] -= 1;
                        self.n[OTHER] += 1;
                        front.as_what = OTHER;
                    }
                } else {
                    front.as_what = OTHER;
                    self.n[OTHER] += 1;
                }
            }
            None => {
                if self.others.insert(copy, self.writes) != Some(self.writes) {
                    self.n[OTHER] += 1;
                }
                self.last = (copy, from, to);
            }
        }
    }

    /// `refreshes` were made together, taking `ns`.
    #[inline]
    pub(super) fn flushed(&mut self, refreshes: usize, ns: u64) {
        if self.writes != 0 {
            self.n[FLUSHES] += 1;
            self.n[NS] += ns;
            self.n[FLUSHED] += refreshes as u64;
        }
    }

    /// The submission is done: its counts go to the frame's.
    pub(super) fn end(&mut self) {
        if self.writes != 0 {
            for (n, v) in COUNT.iter().zip(std::mem::take(&mut self.n)) {
                n.fetch_add(v, Relaxed);
            }
        }
        self.front.clear();
        self.others.clear();
        (self.on, self.writes, self.last) = (false, 0, (0, 0, 0));
    }

    #[cfg(test)]
    pub(super) fn counts(&self) -> [u64; 8] {
        self.n
    }
}

/// The frame line, if title memory was written (printed with `refresh_parts_line`).
#[cfg(windows)]
pub(super) fn line(frames: f64, say: bool) {
    let n: [f64; 8] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed) as f64 / frames);
    if !say || n[WRITES] == 0.0 {
        return;
    }
    tracing::info!(
        target: "victory_gpu::host",
        "refreshes behind title writes per frame (VICTORY_TITLE_SPANS={}): {:.1} title writes, {:.1} flushes behind one ({:.0} refreshes, {:.2} ms); of {:.0} refreshes \
         noted behind one (a copy once behind each), {:.0} were within the front's range and off every range written, {:.0} \
         overlapped one ({:.2} MB in the hull), {:.0} were not in front",
        u8::from(on()),
        n[WRITES],
        n[FLUSHES],
        n[FLUSHED],
        n[NS] / 1e6,
        n[OFF] + n[MET] + n[OTHER],
        n[OFF],
        n[MET],
        n[HULL] / 1e6,
        n[OTHER],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_hull_is_of_what_is_met() {
        assert_eq!(hull(100, 200, &[]), None);
        assert_eq!(hull(100, 200, &[(0, 100), (200, 300)]), None, "edges that only touch");
        assert_eq!(hull(100, 200, &[(0, 101)]), Some((100, 101)));
        assert_eq!(hull(100, 200, &[(199, 300)]), Some((199, 200)));
        assert_eq!(hull(100, 200, &[(190, 195), (0, 50), (110, 120)]), Some((110, 195)));
        assert_eq!(hull(100, 200, &[(0, 1000)]), Some((100, 200)));
        assert_eq!(hull(100, 200, &[(150, 150)]), None, "nothing written");
    }

    #[test]
    fn refreshes_behind_title_writes_are_told_apart() {
        let mut b = Behind { on: true, ..Behind::default() };
        let ahead = [(1, 0, 100), (2, 100, 200), (3, 1000, 2000)];
        let mut written = Vec::new();
        // In front of any title write: not counted.
        b.refresh(1, 0, 10, &written);
        b.title_write(ahead.into_iter());
        written.push((90, 110));
        b.refresh(1, 0, 10, &written);
        b.refresh(1, 20, 30, &written);
        b.refresh(2, 150, 160, &written);
        b.refresh(3, 1000, 1100, &written);
        b.refresh(4, 0, 10, &written);
        b.refresh(4, 50, 60, &written);
        // Writes, flushes, ns, off, met, hull, not in front, flushed.
        assert_eq!(b.counts(), [1, 0, 0, 1, 2, 20, 1, 0]);
        // A range past the front's, of a copy counted as off: not in front; of one met: as it was.
        b.refresh(3, 1900, 2100, &written);
        b.refresh(1, 90, 110, &written);
        assert_eq!(b.counts(), [1, 0, 0, 0, 2, 20, 2, 0]);
        b.flushed(5, 7);
        // Behind another write all come again; what they took of the first is accounted for.
        b.title_write([].into_iter());
        written.push((1500, 1501));
        b.refresh(1, 0, 10, &written);
        b.refresh(2, 150, 160, &written);
        b.refresh(3, 1000, 1100, &written);
        b.refresh(4, 0, 10, &written);
        assert_eq!(b.counts(), [2, 1, 7, 2, 3, 21, 3, 5]);
        // Written anywhere: nothing is in front any more.
        b.title_write([].into_iter());
        b.anywhere();
        b.refresh(1, 0, 10, &written);
        assert_eq!(b.counts(), [3, 1, 7, 2, 3, 21, 4, 5]);
        b.end();
        assert_eq!(b.counts(), [0; 8]);
        assert!(!b.on);
        // Off: nothing is counted.
        b.title_write(ahead.into_iter());
        b.refresh(1, 0, 10, &written);
        assert_eq!(b.counts(), [0; 8]);
    }
}
