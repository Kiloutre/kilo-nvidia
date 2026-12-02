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

/// `VICTORY_WORKER_COLLECT` (read once; launch-time; `2` by default since the s19 test window,
/// part of its -1.07 GiB game private commit bundle; `=0` rolls back): a pipeline worker that
/// finds no work collects its own mimalloc heap before it waits, at most once a second.
/// `2` (the one to use): forced: every page of its own with nothing used goes back to the arenas,
/// retired and full-queue pages too, and the arenas' scheduled purges are done at once. `1`: a
/// normal collect (pages lately retired and the full queue left alone). Unset: `2`. Anything
/// else (`0` too): off.
///
/// Why: a worker translates shaders (the translator's decision-diagram tables reach tens of MB a
/// shader: `structure::Bools`) and then idles for minutes once loading is over. mimalloc frees a
/// thread's empty pages only when that thread collects, which an idle thread never does, so what
/// its last shaders used stays committed. Native probe (`victory translate`, 15,000 real
/// containers from the 11-29 core dump, 8 workers, `VICTORY_HEAP_COUNT=1`; 143 MB live after):
/// mimalloc committed 380 MB once done, 365 MB 2.5 s later after a normal collect on another
/// thread, 335 MB after each worker's normal collect, **169 MB after each worker's forced one**.
pub(crate) fn worker_collect() -> u8 {
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_worker_collect(std::env::var("VICTORY_WORKER_COLLECT").ok().as_deref());
        if mode > 0 {
            tracing::info!(mode, gap_ms = u64::try_from(WORKER_GAP.as_millis()).unwrap_or(u64::MAX),
                "pipeline workers collect their own heap when they find no work (VICTORY_WORKER_COLLECT; 1 normal, 2 forced)");
        }
        mode
    })
}

fn parse_worker_collect(value: Option<&str>) -> u8 {
    match value.map(str::trim) {
        None | Some("2") => 2,
        Some("1") => 1,
        _ => 0,
    }
}

/// The least time between two collects of one worker: a forced collect also purges the
/// arenas, and a worker finds the queue empty many times a second while loading.
pub(crate) const WORKER_GAP: std::time::Duration = std::time::Duration::from_millis(1000);

/// Microseconds the idle workers' collects took, and how many, since the last stats line.
static WORKER_COLLECTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

std::thread_local! {
    /// When this worker last collected its heap.
    static LAST_COLLECT: std::cell::Cell<Option<std::time::Instant>> = const { std::cell::Cell::new(None) };
}

/// A pipeline worker found no work ([`worker_collect`]): `Some(wait)` while its last collect
/// was less than [`WORKER_GAP`] ago (the caller waits at most `wait` for work and asks again,
/// so the collect after the last job of a burst is never skipped); `None` when it is due (the
/// caller then calls [`worker_idle`]) or the switch is off. Reads only a thread-local: callable
/// under the queue's lock.
pub(crate) fn worker_collect_wait() -> Option<std::time::Duration> {
    if worker_collect() == 0 {
        return None;
    }
    let since = LAST_COLLECT.get()?.elapsed();
    (since < WORKER_GAP).then(|| WORKER_GAP - since)
}

/// The idle worker's collect ([`worker_collect`]'s mode; nothing when off). Called without
/// any lock held.
pub(crate) fn worker_idle() {
    worker_idle_with(worker_collect());
}

fn worker_idle_with(mode: u8) {
    if mode == 0 {
        return;
    }
    let began = std::time::Instant::now();
    if mode == 2 {
        collect_forced();
    } else {
        collect();
    }
    let done = std::time::Instant::now();
    LAST_COLLECT.set(Some(done));
    let us = u64::try_from(done.duration_since(began).as_micros()).unwrap_or(u64::MAX);
    WORKER_COLLECTS[0].fetch_add(us, Ordering::Relaxed);
    WORKER_COLLECTS[1].fetch_add(1, Ordering::Relaxed);
}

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
    let (wus, wn) = (WORKER_COLLECTS[0].swap(0, Ordering::Relaxed), WORKER_COLLECTS[1].swap(0, Ordering::Relaxed));
    tracing::info!(
        committed_mib = s.committed >> 20,
        committed_peak_mib = s.committed_peak >> 20,
        reserved_mib = s.reserved >> 20,
        purged_mib = s.purged >> 20,
        purges = s.purge_calls,
        purge_ms = purge_ms().map_or(-1, i64::from),
        collect_us_avg = if n == 0 { 0 } else { us / n },
        worker_collect = worker_collect(),
        worker_collects = wn,
        worker_collect_us_avg = if wn == 0 { 0 } else { wus / wn },
        worker_collect_us_total = wus,
        "mimalloc: committed by the allocator (VICTORY_MI_PURGE_MS; idle pipeline workers' collects: VICTORY_WORKER_COLLECT)"
    );
}

/// This thread's heap collected (`mi_collect(false)`): its pages that other threads freed
/// blocks into are taken back, empty ones go back to the arenas, expired purges run.
pub(crate) fn collect() {
    // SAFETY: no arguments to get wrong; mimalloc's collect is thread-safe.
    unsafe { mi_collect(false) };
}

/// A forced collect of the calling thread's heap: its free lists, the pages other threads freed
/// into, its retired and full pages with nothing used, and every purge scheduled in the arenas,
/// due or not, program-wide (`VICTORY_WORKER_COLLECT=2`, the offline probe).
pub(crate) fn collect_forced() {
    // SAFETY: as in `collect`.
    unsafe { mi_collect(true) };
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
    fn the_worker_switch_is_one_two_or_off() {
        // Unset: forced (2), the default since the s19 test window.
        assert_eq!(parse_worker_collect(None), 2);
        assert_eq!(parse_worker_collect(Some("")), 0);
        assert_eq!(parse_worker_collect(Some("0")), 0);
        assert_eq!(parse_worker_collect(Some("3")), 0);
        assert_eq!(parse_worker_collect(Some(" 1 ")), 1);
        assert_eq!(parse_worker_collect(Some("2")), 2);
    }

    /// The fixture of `VICTORY_WORKER_COLLECT=2`: four threads make and free what translating
    /// workers do (tables that grow by doubling, many small blocks, some freed by another
    /// worker), then idle, alive. Other threads' collects leave pages committed; each worker's
    /// own forced collect ([`worker_idle`] in mode 2) gives them back. Prints mimalloc's committed
    /// bytes at each step. (The real workload: `victory translate` with `VICTORY_HEAP_COUNT=1`,
    /// whose probe lines say the same steps; see [`worker_collect`].)
    #[test]
    #[ignore = "measures process-wide memory (a few hundred MB, 4 s): run alone, --ignored --test-threads=1"]
    fn idle_workers_own_forced_collects_give_back_what_they_freed() {
        use std::sync::{Arc, Barrier, Mutex, mpsc};
        const WORKERS: usize = 4;
        let mb = |b: u64| b as f64 / (1u64 << 20) as f64;
        let committed = || {
            collect();
            stats().expect("mimalloc stats").committed
        };
        let base = committed();
        let shared: Arc<Mutex<Vec<Vec<u8>>>> = Arc::default();
        let done = Arc::new(Barrier::new(WORKERS + 1));
        let mut steps = Vec::new();
        let mut workers = Vec::new();
        for w in 0..WORKERS as u64 {
            let (to_worker, from_main) = mpsc::channel::<u8>();
            steps.push(to_worker);
            let (shared, done) = (shared.clone(), done.clone());
            workers.push(std::thread::spawn(move || {
                for round in 0..4u64 {
                    let mut nodes: Vec<(u32, u32, u32)> = Vec::new();
                    let mut unique: std::collections::HashMap<u64, u32> = Default::default();
                    let mut small: Vec<Vec<u8>> = Vec::new();
                    for i in 0..(400_000 + 50_000 * (round + w)) {
                        nodes.push((i as u32, (i ^ round) as u32, 7));
                        unique.insert(i.wrapping_mul(0x9e37_79b9_7f4a_7c15), i as u32);
                        if i % 4 == 0 {
                            let block = vec![i as u8; 32 + (i as usize % 13) * 96];
                            if i % 12 == 0 {
                                // Freed by whichever worker takes it.
                                let mut pool = shared.lock().unwrap_or_else(|e| e.into_inner());
                                pool.push(block);
                                if pool.len() > 2_000 {
                                    pool.drain(..1_000);
                                }
                            } else {
                                small.push(block);
                            }
                        }
                    }
                    // Freed out of order, as an IR's blocks are.
                    small.sort_by_key(|b| b.len());
                    std::hint::black_box((&nodes, &unique, &small));
                }
                done.wait();
                while let Ok(step) = from_main.recv() {
                    match step {
                        1 => collect(),
                        2 => {
                            LAST_COLLECT.set(None);
                            assert_eq!(worker_collect_wait(), None);
                            worker_idle_with(2);
                        }
                        _ => break,
                    }
                    done.wait();
                }
            }));
        }
        done.wait();
        shared.lock().unwrap_or_else(|e| e.into_inner()).clear();
        let wait = || std::thread::sleep(std::time::Duration::from_millis(1300));
        let step = |n: u8| {
            for s in &steps {
                s.send(n).unwrap();
            }
            done.wait();
            wait();
            committed()
        };
        wait();
        let idle = committed();
        let normal = step(1);
        let forced = step(2);
        for s in &steps {
            s.send(0).unwrap();
        }
        for w in workers {
            w.join().unwrap();
        }
        println!(
            "worker collect fixture: mimalloc committed before {:.1} MB; {WORKERS} workers idle, alive, \
             after another thread's collects {:.1} MB; after their own normal collects {:.1} MB; \
             after their own forced collects {:.1} MB",
            mb(base),
            mb(idle),
            mb(normal),
            mb(forced)
        );
        assert!(forced <= idle, "forced collects gave nothing back: {} -> {}", mb(idle), mb(forced));
        if idle > base + (32 << 20) {
            assert!(
                forced < base + (idle - base) / 2,
                "the forced collects gave back at least half: {} -> {} -> {}",
                mb(base),
                mb(idle),
                mb(forced)
            );
        }
    }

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
