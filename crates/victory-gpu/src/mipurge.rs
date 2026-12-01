//! When mimalloc gives freed memory back to Windows (`VICTORY_MI_PURGE_MS`, read once at launch;
//! unset: mimalloc's defaults, as before).
//!
//! mimalloc (v3, the global allocator) gives a freed arena slice back only by a *purge*,
//! scheduled `purge_delay` (1000 ms) after the free and carried out when some thread next
//! collects (a page freed or abandoned, a heap collect, every 10,000 slow-path allocations of a
//! thread). A block over 512 KiB has a page of its own, owned by the thread that allocated it;
//! a free from another thread only queues the block on that page, which goes back to the arena
//! when the owner collects. So buffers the layer frees can stay in memory long after.
//!
//! With `VICTORY_MI_PURGE_MS=<ms>` the purge delay is `<ms>` (`0`: a slice is decommitted when it
//! is freed back to the arena), set when the host is made, before the frames' allocations; and
//! the submitting thread collects its own heap at every sweep (once a second, [`tick`]), which
//! releases its pages that other threads freed into and purges what has expired. Every tenth
//! sweep, with the switch or without, the log says mimalloc's committed bytes ([`stats`]).
//!
//! The cost is the decommit and the page faults of committing again: a buffer freed and made
//! again within the delay keeps its pages, one made after it gets fresh zero pages.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// `mi_option_t` of mimalloc v3.3.2 (`libmimalloc-sys` 0.1.49, `v3/include/mimalloc.h`).
const PURGE_DELAY: i32 = 15;
const ARENA_PURGE_MULT: i32 = 24;
const GENERIC_COLLECT: i32 = 34;

// The bundled mimalloc, linked statically through `libmimalloc-sys` (the `mimalloc` crate's
// global allocator); these are its exported C functions.
unsafe extern "C" {
    fn mi_option_get(option: i32) -> std::ffi::c_long;
    fn mi_option_set(option: i32, value: std::ffi::c_long);
    fn mi_collect(force: bool);
    fn mi_stats_get_json(buf_size: usize, buf: *mut std::ffi::c_char) -> *mut std::ffi::c_char;
}

/// The switch's value: milliseconds, `0` and up; anything else is off.
fn parse(value: Option<&str>) -> Option<u32> {
    value?.trim().parse().ok()
}

/// `VICTORY_MI_PURGE_MS`, read once.
pub(crate) fn purge_ms() -> Option<u32> {
    static MS: OnceLock<Option<u32>> = OnceLock::new();
    *MS.get_or_init(|| parse(std::env::var("VICTORY_MI_PURGE_MS").ok().as_deref()))
}

/// Sets the purge delay if the switch asks for one; once, at the host's making (and by the
/// native bench).
pub(crate) fn apply() {
    static DONE: OnceLock<()> = OnceLock::new();
    DONE.get_or_init(|| {
        let Some(ms) = purge_ms() else {
            return;
        };
        // SAFETY: mimalloc's option calls take any option number of its own enum and any value.
        let (before, mult, generic) = unsafe {
            let before = mi_option_get(PURGE_DELAY);
            mi_option_set(PURGE_DELAY, ms as std::ffi::c_long);
            (before, mi_option_get(ARENA_PURGE_MULT), mi_option_get(GENERIC_COLLECT))
        };
        tracing::info!(purge_ms = ms, was_ms = before, arena_purge_mult = mult, generic_collect = generic,
            "mimalloc purge delay set (VICTORY_MI_PURGE_MS); the submitting thread collects its heap once a second");
    });
}

/// Microseconds the sweeps' collects took, and how many, since the last stats line.
static COLLECTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// At the sweep, on the submitting thread: its heap collected (with the switch), and every
/// tenth call mimalloc's committed bytes said.
pub(crate) fn tick() {
    if purge_ms().is_some() {
        let began = std::time::Instant::now();
        collect();
        COLLECTS[0].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        COLLECTS[1].fetch_add(1, Ordering::Relaxed);
    }
    static CALLS: AtomicU64 = AtomicU64::new(0);
    if CALLS.fetch_add(1, Ordering::Relaxed) % 10 != 0 {
        return;
    }
    let Some(s) = stats() else {
        return;
    };
    let (us, n) = (COLLECTS[0].swap(0, Ordering::Relaxed), COLLECTS[1].swap(0, Ordering::Relaxed));
    tracing::info!(
        committed_mib = s.committed >> 20,
        committed_peak_mib = s.committed_peak >> 20,
        reserved_mib = s.reserved >> 20,
        purged_mib = s.purged >> 20,
        purges = s.purge_calls,
        purge_ms = purge_ms().map_or(-1, i64::from),
        collect_us_avg = if n == 0 { 0 } else { us / n },
        "mimalloc: committed by the allocator (VICTORY_MI_PURGE_MS)"
    );
}

/// This thread's heap collected (`mi_collect(false)`): its pages that other threads freed
/// blocks into are taken back, empty ones go back to the arenas, expired purges run.
pub(crate) fn collect() {
    // SAFETY: no arguments to get wrong; mimalloc's collect is thread-safe.
    unsafe { mi_collect(false) };
}

/// mimalloc's own memory accounting (bytes; `purged` in all since the start).
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Stats {
    pub(crate) committed: u64,
    pub(crate) committed_peak: u64,
    pub(crate) reserved: u64,
    pub(crate) purged: u64,
    pub(crate) purge_calls: u64,
}

/// [`Stats`] from `mi_stats_get_json` (its OS-level counts are kept in release builds too).
pub(crate) fn stats() -> Option<Stats> {
    let mut buf = vec![0u8; 32 << 10];
    // SAFETY: the buffer is writable for its length; mimalloc writes a NUL-terminated string
    // into it (cut at the length) and returns it, or null.
    let out = unsafe { mi_stats_get_json(buf.len(), buf.as_mut_ptr().cast()) };
    if out.is_null() {
        return None;
    }
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    let json = std::str::from_utf8(&buf[..end]).ok()?;
    Some(Stats {
        committed: field(json, "committed", "current")?,
        committed_peak: field(json, "committed", "peak").unwrap_or(0),
        reserved: field(json, "reserved", "current").unwrap_or(0),
        purged: counter(json, "purged").unwrap_or(0),
        purge_calls: counter(json, "purge_calls").unwrap_or(0),
    })
}

/// A counter of mimalloc's stats JSON: `"<name>": N,`.
fn counter(json: &str, name: &str) -> Option<u64> {
    let k = json.find(&format!("\"{name}\": "))? + name.len() + 4;
    let digits: String = json[k..].chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
    digits.parse::<i64>().ok().map(|v| v.max(0) as u64)
}

/// `"<stat>": { ... "<key>": N ... }` of mimalloc's stats JSON.
fn field(json: &str, stat: &str, key: &str) -> Option<u64> {
    let at = json.find(&format!("\"{stat}\":"))?;
    let body = &json[at..];
    let body = &body[..body.find('}')?];
    let k = body.find(&format!("\"{key}\":"))? + key.len() + 3;
    let digits: String = body[k..].trim_start().chars().take_while(|c| c.is_ascii_digit() || *c == '-').collect();
    digits.parse::<i64>().ok().map(|v| v.max(0) as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_milliseconds_or_off() {
        assert_eq!(parse(None), None);
        assert_eq!(parse(Some("")), None);
        assert_eq!(parse(Some("off")), None);
        assert_eq!(parse(Some("-1")), None);
        assert_eq!(parse(Some("0")), Some(0));
        assert_eq!(parse(Some(" 100 ")), Some(100));
    }

    #[test]
    fn option_numbers_are_those_of_the_bundled_mimalloc() {
        // The defaults of v3.3.2 (`options.c`), unless the environment sets them: a wrong
        // option number would read another option's value.
        if std::env::vars().any(|(k, _)| k.to_ascii_uppercase().starts_with("MIMALLOC_")) {
            return;
        }
        // SAFETY: as in `apply`.
        unsafe {
            assert_eq!(mi_option_get(ARENA_PURGE_MULT), 1);
            assert_eq!(mi_option_get(GENERIC_COLLECT), 10_000);
            // Another test may have set it (`apply` in the bench): 1000 or the switch's.
            let delay = mi_option_get(PURGE_DELAY);
            assert!(delay == 1000 || Some(delay as u32) == purge_ms(), "purge_delay {delay}");
        }
    }

    #[test]
    fn stats_say_what_is_committed() {
        let s = stats().expect("mimalloc stats");
        assert!(s.committed > 0 && s.reserved >= s.committed, "{s:?}");
        let held = vec![1u8; 64 << 20];
        let more = stats().expect("mimalloc stats");
        assert!(more.committed >= s.committed + (60 << 20) || more.committed_peak >= 60 << 20, "{s:?} then {more:?}");
        drop(held);
    }

    #[test]
    fn stats_field_reads_the_json_shape() {
        let json = "{\n  \"reserved\": { \"total\": 9, \"peak\": 8, \"current\": 7 },\n  \"committed\": { \"total\": 5, \"peak\": 4, \"current\": 3 },\n  \"purged\": 2,\n  \"purge_calls\": 11,\n  \"arena_count\": { \"total\": 1 }\n}";
        assert_eq!(field(json, "committed", "current"), Some(3));
        assert_eq!(field(json, "committed", "peak"), Some(4));
        assert_eq!(field(json, "reserved", "current"), Some(7));
        assert_eq!(counter(json, "purged"), Some(2));
        assert_eq!(counter(json, "purge_calls"), Some(11));
        assert_eq!(field(json, "nothing", "total"), None);
    }
}
