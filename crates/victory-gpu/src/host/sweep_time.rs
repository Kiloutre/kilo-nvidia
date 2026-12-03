//! The once-a-second work on the submitting thread, timed in every build: the sweep (`sweep`
//! in `host.rs`) and its parts that may take long (the three `let_go_idle`, the residency
//! refresh, the memory line, the allocator purge), the part of the sweep that runs at every
//! submission, and the frame-rate line's own work. Logged once a second with the frame-rate
//! line: runs, total and longest of each since the last one.
//!
//! It answers whether the sweep is worth moving off the submitting thread (the review
//! `analysis/inspect-new-layers-20261203.md`, row P2: worth a port if its longest run is 2 ms or
//! more).

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// What is timed.
#[derive(Clone, Copy)]
pub(super) enum Stage {
    /// The once-a-second sweep, whole.
    Sweep = 0,
    /// Of it: copies of windows of title memory nothing names (`shadow::let_go_idle`).
    Shadows,
    /// Of it: host copies of textures (`texture::let_go_idle`).
    Textures,
    /// Staging and the rest of `resource::let_go_idle` (also at a reclaim request, any submission).
    Resources,
    /// Of it: `residency::refresh`.
    Residency,
    /// Of it: the card's memory asked, the pool's room and the memory line (`memory_now`).
    Memory,
    /// Of it: this thread's allocator heap collected (`mipurge::tick`).
    Purge,
    /// The part of the sweep run at every submission (before its once-a-second gate).
    EverySubmission,
    /// The frame-rate line's own work, the previous second.
    Summary,
}

const STAGES: usize = 9;

const NAMES: [&str; STAGES] = [
    "the sweep",
    "idle copies let go",
    "idle texture copies let go",
    "idle resources let go",
    "residency refresh",
    "memory line",
    "allocator purge",
    "the sweep's part at every submission",
    "the frame-rate line's own work",
];

/// Per stage: runs, total ns, longest ns.
static TIMES: [[AtomicU64; 3]; STAGES] = [const { [const { AtomicU64::new(0) }; 3] }; STAGES];

/// One run of `stage`, begun at `since`.
pub(super) fn add(stage: Stage, since: Instant) {
    let ns = since.elapsed().as_nanos() as u64;
    let t = &TIMES[stage as usize];
    t[0].fetch_add(1, Ordering::Relaxed);
    t[1].fetch_add(ns, Ordering::Relaxed);
    t[2].fetch_max(ns, Ordering::Relaxed);
}

/// `work`, timed as `stage`.
pub(super) fn time<R>(stage: Stage, work: impl FnOnce() -> R) -> R {
    let since = Instant::now();
    let out = work();
    add(stage, since);
    out
}

/// Times the frame-rate line's own work until dropped.
pub(super) struct Summary(Instant);

impl Summary {
    pub(super) fn begin() -> Self {
        Self(Instant::now())
    }
}

impl Drop for Summary {
    fn drop(&mut self) {
        add(Stage::Summary, self.0);
    }
}

/// The counts since the last call, per stage: (runs, total ms, longest ms).
fn take() -> [(u64, f64, f64); STAGES] {
    std::array::from_fn(|i| {
        let t = &TIMES[i];
        let runs = t[0].swap(0, Ordering::Relaxed);
        let total = t[1].swap(0, Ordering::Relaxed) as f64 / 1e6;
        let longest = t[2].swap(0, Ordering::Relaxed) as f64 / 1e6;
        (runs, total, longest)
    })
}

fn describe(times: &[(u64, f64, f64); STAGES]) -> String {
    let mut out = String::new();
    for (name, &(runs, total, longest)) in NAMES.iter().zip(times) {
        if !out.is_empty() {
            out.push_str("; ");
        }
        out.push_str(&format!("{name} {runs} runs {total:.2} ms (longest {longest:.2} ms)"));
    }
    out
}

/// Once a second, on the frame-rate line. `closed_empty`: host lists closed empty after a
/// failed close in the run (`VICTORY_CLOSE_RECOVER`).
pub(super) fn line(closed_empty: u64) {
    let times = take();
    tracing::info!(
        "once-a-second work on the submitting thread this second: {}; host lists closed empty after a failed close \
         (VICTORY_CLOSE_RECOVER): {closed_empty} in the run",
        describe(&times)
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runs_total_and_longest_are_kept_and_taken() {
        // (Other tests may sweep at the same time: only lower bounds are checked here.)
        let since = Instant::now() - std::time::Duration::from_millis(3);
        add(Stage::Purge, since);
        time(Stage::Purge, || std::thread::sleep(std::time::Duration::from_millis(1)));
        let times = take();
        let (runs, total, longest) = times[Stage::Purge as usize];
        assert!(runs >= 2, "{runs}");
        assert!(total >= 4.0, "{total}");
        assert!(longest >= 3.0, "{longest}");
        let text = describe(&times);
        assert!(text.contains("allocator purge"), "{text}");
        assert!(text.contains("longest"), "{text}");
    }
}
