//! What the trims under the PC's memory pressure let go, and how much of the
//! same kind is made again soon after: whether a trim saves memory or only
//! moves the cost of making it again to the next frames. Counted in every
//! build; said once a second with the sweep's line ([`super::sweep_time`]).
//!
//! Pooled kinds (scratch chunks, UAV spares, copy sources, host lists) are
//! interchangeable: one made while a trim of its kind let go others in the
//! last [`WINDOW_MS`] is counted as made again, up to the number let go. A
//! texture's host copy is counted as made again only when that same texture
//! makes its copy again within [`WINDOW_MS`] of losing it to the pressure.

use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// How soon after a trim a new object of its kind counts as made again.
pub(crate) const WINDOW_MS: u64 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// Spare scratch chunks ([`super::trim_spare_chunks`]).
    ScratchChunks,
    /// Spare UAV buffers ([`super::uav_pool`]).
    UavSpares,
    /// Pooled copy sources ([`super::trim_spare_uploads`]).
    CopySources,
    /// Idle host lists and their allocators (`crate::list::trim_idle`).
    HostLists,
    /// Host copies of textures let go for the PC's memory
    /// (`crate::resource::let_go_idle`, unmapped ones only).
    TextureCopies,
}

const KINDS: usize = 5;

const NAMES: [&str; KINDS] = [
    "scratch chunks",
    "UAV spares",
    "copy sources",
    "host lists",
    "texture host copies",
];

/// Per kind: let go, their bytes, made again within the window, their bytes
/// (since the start); the last trim's moment (ms, 0: none yet) and how many
/// of what it let go may still be counted as made again.
struct Counts {
    went: AtomicU64,
    went_bytes: AtomicU64,
    again: AtomicU64,
    again_bytes: AtomicU64,
    last_ms: AtomicU64,
    owed: AtomicU64,
}

impl Counts {
    const fn new() -> Self {
        Counts {
            went: AtomicU64::new(0),
            went_bytes: AtomicU64::new(0),
            again: AtomicU64::new(0),
            again_bytes: AtomicU64::new(0),
            last_ms: AtomicU64::new(0),
            owed: AtomicU64::new(0),
        }
    }
}

static COUNTS: [Counts; KINDS] = [const { Counts::new() }; KINDS];

fn now() -> u64 {
    // (Never 0: 0 says "no trim yet".)
    super::now_ms().max(1)
}

/// A trim of `kind` let go `count` objects of `bytes` in all.
pub(crate) fn let_go(kind: Kind, count: u64, bytes: u64) {
    let_go_at(&COUNTS[kind as usize], count, bytes, now());
}

fn let_go_at(c: &Counts, count: u64, bytes: u64, now: u64) {
    if count == 0 {
        return;
    }
    c.went.fetch_add(count, Relaxed);
    c.went_bytes.fetch_add(bytes, Relaxed);
    let last = c.last_ms.swap(now, Relaxed);
    if last == 0 || now.saturating_sub(last) > WINDOW_MS {
        c.owed.store(count, Relaxed);
    } else {
        c.owed.fetch_add(count, Relaxed);
    }
}

/// A pooled object of `kind` (`bytes`) was made because none was spare.
/// Cheap when no trim of its kind ran lately: one load.
pub(crate) fn made(kind: Kind, bytes: u64) {
    let c = &COUNTS[kind as usize];
    if c.last_ms.load(Relaxed) == 0 {
        return;
    }
    made_at(c, bytes, now());
}

fn made_at(c: &Counts, bytes: u64, now: u64) {
    let last = c.last_ms.load(Relaxed);
    if last == 0 || now.saturating_sub(last) > WINDOW_MS {
        return;
    }
    if c.owed.fetch_update(Relaxed, Relaxed, |owed| owed.checked_sub(1)).is_ok() {
        c.again.fetch_add(1, Relaxed);
        c.again_bytes.fetch_add(bytes, Relaxed);
    }
}

/// The moment to keep with an object let go by a trim of its own
/// ([`made_again_since`]).
pub(crate) fn stamp() -> u64 {
    now()
}

/// One object of `kind` let go by a pressured trim at `stamp` ([`stamp`], 0:
/// not) was made again (`bytes`): counted if within the window.
pub(crate) fn made_again_since(kind: Kind, stamp: u64, bytes: u64) {
    if stamp == 0 || now().saturating_sub(stamp) > WINDOW_MS {
        return;
    }
    let c = &COUNTS[kind as usize];
    c.again.fetch_add(1, Relaxed);
    c.again_bytes.fetch_add(bytes, Relaxed);
}

fn snapshot() -> [[u64; 4]; KINDS] {
    std::array::from_fn(|k| {
        let c = &COUNTS[k];
        [c.went.load(Relaxed), c.went_bytes.load(Relaxed), c.again.load(Relaxed), c.again_bytes.load(Relaxed)]
    })
}

fn mb(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 20) as f64
}

/// For the sweep's line: this second's and the run's let go and made again,
/// per kind.
pub(crate) fn said() -> String {
    static LAST: Mutex<Option<[[u64; 4]; KINDS]>> = Mutex::new(None);
    let now = snapshot();
    let before = LAST.lock().unwrap_or_else(|e| e.into_inner()).replace(now).unwrap_or([[0; 4]; KINDS]);
    let parts: Vec<String> = (0..KINDS)
        .map(|k| {
            let [w, wb, a, ab] = now[k];
            let [pw, pwb, pa, pab] = before[k];
            format!(
                "{} {} let go ({:.1} MB), {} made again ({:.1} MB) this second; in the run {} let go ({:.0} MB), {} made again within 10 s ({:.0} MB, {:.0}%)",
                NAMES[k],
                w - pw,
                mb(wb - pwb),
                a - pa,
                mb(ab - pab),
                w,
                mb(wb),
                a,
                mb(ab),
                if w == 0 { 0.0 } else { a as f64 * 100.0 / w as f64 },
            )
        })
        .collect();
    format!("pressure trims' churn: {}", parts.join("; "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_kind_counts_what_is_made_within_the_window_up_to_what_went() {
        let c = &Counts::new();
        let k = c;
        let_go_at(k, 3, 300, 1_000);
        for at in [1_500, 2_000, 3_000, 4_000] {
            made_at(k, 100, at);
        }
        // Three let go, four made: three counted.
        assert_eq!(c.again.load(Relaxed), 3);
        assert_eq!(c.again_bytes.load(Relaxed), 300);
        // Past the window: not counted, though owed.
        let_go_at(k, 2, 200, 20_000);
        made_at(k, 100, 20_000 + WINDOW_MS + 1);
        assert_eq!(c.again.load(Relaxed), 3);
        // A trim long after the last starts afresh (the 2 owed are dropped).
        let_go_at(k, 1, 100, 50_000);
        made_at(k, 100, 50_001);
        made_at(k, 100, 50_002);
        assert_eq!(c.again.load(Relaxed), 4);
        assert_eq!(c.went.load(Relaxed), 6);
        assert_eq!(c.went_bytes.load(Relaxed), 600);
    }

    #[test]
    fn nothing_counts_before_a_trim() {
        let c = &Counts::new();
        made_at(c, 1, 5_000);
        assert_eq!(c.again.load(Relaxed), 0);
        let_go_at(c, 0, 0, 5_000);
        assert_eq!(c.last_ms.load(Relaxed), 0);
        made_at(c, 1, 5_001);
        assert_eq!(c.again.load(Relaxed), 0);
    }

    #[test]
    fn the_line_names_every_kind() {
        let line = said();
        for name in NAMES {
            assert!(line.contains(name), "{line}");
        }
    }
}
