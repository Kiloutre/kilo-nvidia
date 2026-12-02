//! What of a submission's refresh steps a list could leave out as it records
//! (`VICTORY_REFRESH_STEPS=1`, off by default, live). Counts only: nothing here changes what is
//! recorded or refreshed.
//!
//! A list notes a refresh of a host copy for each range its draws use, and leaves out a range it
//! has noted already (`HostList::defer_refresh`) since it last wrote title memory. A range that
//! lies within another it noted since then is noted again: the steps are walked three times at
//! the submission, some 36,000 a frame. Counted per list, since its last title write
//! (`Step::Copy`, `Step::Placed`, `Step::Run`, as `Deferred::title_written`):
//!
//! - those within one noted range of the same copy (left out, the same is refreshed);
//! - of them, those with the copy given to shaders between (`Step::GpuWrite`): left out by an
//!   exact repeat today as well, but they come after what the shaders write in their turn;
//! - the copies (the steps left if the ranges of a copy were one).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// A step, as counted.
pub(super) enum What {
    /// Copy, from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written.
    Title,
    Other,
}

// Refresh steps; within a noted range; of those with a shader write of the copy between; the
// copies of lists, per epoch; steps of any kind; lists.
static COUNT: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

// Refreshes the lists left out as they recorded (unless `VICTORY_COVERED_REFRESH=0`).
static LEFT_OUT: AtomicU64 = AtomicU64::new(0);

#[cfg(windows)]
pub(super) fn on() -> bool {
    crate::asked_for!("VICTORY_REFRESH_STEPS")
}

/// One list's steps, in order, and the refreshes it left out ([`super::covered`]).
#[cfg(windows)]
pub(super) fn list<'a>(steps: impl Iterator<Item = &'a super::Step>, left_out: u64) {
    use super::Step;
    let what = steps.map(|step| match step {
        Step::Refresh(copy, at, len) => What::Refresh(std::sync::Arc::as_ptr(copy) as usize, *at, *at + *len),
        Step::GpuWrite(copy, ..) => What::Write(std::sync::Arc::as_ptr(copy) as usize),
        Step::Copy(..) | Step::Placed(_) | Step::Run(_) => What::Title,
        _ => What::Other,
    });
    for (n, v) in COUNT.iter().zip(counted(what)) {
        n.fetch_add(v, Relaxed);
    }
    LEFT_OUT.fetch_add(left_out, Relaxed);
}

/// [`COUNT`] of one list.
pub(super) fn counted(steps: impl Iterator<Item = What>) -> [u64; 6] {
    let mut n = [0; 6];
    n[5] = 1;
    // The ranges of each copy, and whether it was given to shaders since they were noted; only
    // those not within another.
    let mut ranges: HashMap<usize, Vec<(usize, usize, bool)>> = HashMap::new();
    for step in steps {
        n[4] += 1;
        match step {
            What::Refresh(copy, from, to) => {
                n[0] += 1;
                let noted = ranges.entry(copy).or_default();
                if noted.is_empty() {
                    n[3] += 1;
                }
                let within = |r: &(usize, usize, bool)| r.0 <= from && to <= r.1;
                if noted.iter().any(|r| within(r) && !r.2) {
                    n[1] += 1;
                    continue;
                }
                if noted.iter().any(within) {
                    n[1] += 1;
                    n[2] += 1;
                    continue;
                }
                noted.retain(|r| !(from <= r.0 && r.1 <= to));
                noted.push((from, to, false));
            }
            What::Write(copy) => {
                for r in ranges.get_mut(&copy).into_iter().flatten() {
                    r.2 = true;
                }
            }
            What::Title => ranges.clear(),
            What::Other => {}
        }
    }
    n
}

/// The frame line, if the counter was on since the last.
#[cfg(windows)]
pub(super) fn line(frames: f64) {
    let n: [f64; 6] = std::array::from_fn(|i| COUNT[i].swap(0, Relaxed) as f64 / frames);
    let left_out = LEFT_OUT.swap(0, Relaxed) as f64 / frames;
    if n[5] > 0.0 {
        tracing::info!(
            target: "victory_gpu::host",
            "refresh steps per frame (VICTORY_REFRESH_STEPS): {:.0} of {:.0} steps of {:.1} lists; {:.0} within a range the list had noted \
             ({:.0} of them behind a shader write of the copy), {:.0} copies of lists; {left_out:.0} left out as recorded (VICTORY_COVERED_REFRESH)",
            n[0],
            n[4],
            n[5],
            n[1],
            n[2],
            n[3],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::What::*;
    use super::*;

    #[test]
    fn ranges_within_a_noted_one_are_counted_until_title_memory_is_written() {
        let n = counted(
            [
                Refresh(1, 0, 100),
                Refresh(1, 10, 20),
                Refresh(2, 10, 20),
                Refresh(1, 90, 110),
                Other,
                // Over two noted ranges together, in neither.
                Refresh(1, 95, 105),
                Refresh(1, 5, 108),
                Title,
                Refresh(1, 10, 20),
            ]
            .into_iter(),
        );
        // Within: 10..20 and 95..105 (in 90..110).
        assert_eq!(n, [7, 2, 0, 3, 9, 1]);
    }

    #[test]
    fn a_shader_write_between_is_told_apart() {
        let n = counted(
            [Refresh(1, 0, 100), Write(2), Refresh(1, 0, 10), Write(1), Refresh(1, 20, 30), Refresh(1, 0, 200), Refresh(1, 0, 10)]
                .into_iter(),
        );
        assert_eq!(n, [5, 3, 1, 1, 7, 1]);
    }
}
