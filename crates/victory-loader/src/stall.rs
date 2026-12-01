//! Where every thread is while the frames stand still, in every build:
//! `VICTORY_STALL_STACKS=1` (off by default) starts a watchdog that looks at
//! the count of presented frames ten times a second. When it has not moved
//! for 1.5 s, it takes every other thread's stack (one thread at a time:
//! suspended only while its registers and stack are copied, as
//! `VICTORY_STACKS` does) and writes them, with each thread's processor time
//! and the process's page faults, to a file beside the play log
//! (`<log>.stalls.txt`). It does so again every second while the frames stay
//! still (at most four times a stall), and for at most six stalls a run. When
//! the frames move again, it writes how long they stood and the names of the
//! functions in the stacks (the system's symbol library, `dbghelp`, with the
//! `.pdb` beside the program; never a symbol server).
//!
//! `VICTORY_STALL_STACKS=<ms>[,<stalls>[,<samples>[,<every ms>]]]` sets the
//! wait, the stalls, the samples per stall and the time between them;
//! `VICTORY_STALL_SYMBOLS=0` leaves the names out (the file keeps
//! `module+offset` either way).
//!
//! Before any thread is suspended, each sample asks the kernel for every
//! thread's scheduling state and wait reason (`NtQuerySystemInformation`,
//! which suspends nothing and waits for nothing): a thread inside the memory
//! manager with its APCs off (holding or waiting for the working-set or
//! address-space lock) cannot be suspended until it leaves, but its state
//! (`Waiting (WrPushLock)`, `Running`) is still known. The same snapshot gives
//! the process's hard page faults.
//!
//! Nothing is written to the play log while the frames stand: the log's
//! writer may be what waits. Each sample is written and flushed before the
//! next thread is looked at past the first, so a stall that ends in a crash
//! keeps what was seen.

use std::collections::{BTreeSet, HashMap};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, HANDLE};
use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetProcessTimes, GetThreadTimes, OpenThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION,
    THREAD_SUSPEND_RESUME,
};

use crate::crash::locate;
use crate::stacks::{frames_of, name_of, other_threads, start_of};

/// What `VICTORY_STALL_STACKS` asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Settings {
    /// Frames still this long make a stall.
    after: Duration,
    /// Stalls sampled in a run.
    stalls: u32,
    /// Samples in one stall.
    samples: u32,
    /// Between the samples of one stall.
    every: Duration,
}

const DEFAULTS: Settings = Settings {
    after: Duration::from_millis(1500),
    stalls: 6,
    samples: 4,
    every: Duration::from_millis(1000),
};

/// How often the frame count is looked at.
const POLL: Duration = Duration::from_millis(100);

/// How often, between stalls, the kernel's snapshot is taken anyway: it keeps
/// the snapshot's buffer, its code and its maps in the working set, so the
/// first states of a stall need no page fault. If the stall is the process's
/// working-set lock, a fault there would wait for the stall to end.
const WARM: Duration = Duration::from_secs(1);

/// `None` for off (unset, empty, `0`); `1` or `on` for the defaults; else
/// `<ms>[,<stalls>[,<samples>[,<every ms>]]]` (a wait under 100 ms is taken
/// as 100 ms; parts left out or unreadable keep their defaults).
fn settings(value: Option<&str>) -> Option<Settings> {
    let value = value?.trim();
    if value.is_empty() || value == "0" {
        return None;
    }
    if value == "1" || value.eq_ignore_ascii_case("on") {
        return Some(DEFAULTS);
    }
    let parts: Vec<Option<u64>> = value.split(',').map(|p| p.trim().parse::<u64>().ok()).collect();
    let part = |i: usize| parts.get(i).copied().flatten();
    Some(Settings {
        after: part(0).map_or(DEFAULTS.after, |ms| Duration::from_millis(ms.max(100))),
        stalls: part(1).map_or(DEFAULTS.stalls, |n| n.clamp(1, 1000) as u32),
        samples: part(2).map_or(DEFAULTS.samples, |n| n.clamp(1, 100) as u32),
        every: part(3).map_or(DEFAULTS.every, |ms| Duration::from_millis(ms.max(100))),
    })
}

/// The file beside the play log (`VICTORY_LOG_FILE`): its name with
/// `.stalls.txt` for its extension; `fallback` without a play log.
fn file_beside(log: Option<&Path>, fallback: &Path) -> PathBuf {
    match log {
        Some(log) if log.file_name().is_some() => log.with_extension("stalls.txt"),
        _ => fallback.to_path_buf(),
    }
}

/// Starts the watchdog if `VICTORY_STALL_STACKS` asks for it. `progress`
/// says how many frames were presented so far (it must not block);
/// `fallback` is the file written when there is no play log.
pub fn watch_stalls(progress: fn() -> u64, fallback: PathBuf) {
    let Some(settings) = settings(std::env::var("VICTORY_STALL_STACKS").ok().as_deref()) else {
        return;
    };
    let log = std::env::var_os("VICTORY_LOG_FILE").filter(|v| !v.is_empty()).map(PathBuf::from);
    let path = file_beside(log.as_deref(), &fallback);
    let symbols = std::env::var_os("VICTORY_STALL_SYMBOLS").is_none_or(|v| v != "0");
    let file = match std::fs::OpenOptions::new().create(true).append(true).open(&path) {
        Ok(file) => file,
        Err(error) => {
            tracing::warn!(%error, path = %path.display(), "stall sampler: no file, so no sampler");
            return;
        }
    };
    crate::threads::time_notices();
    tracing::info!(
        path = %path.display(),
        after_ms = settings.after.as_millis() as u64,
        stalls = settings.stalls,
        samples = settings.samples,
        every_ms = settings.every.as_millis() as u64,
        symbols,
        "stall sampler: every thread's stack is written there when no frame is presented for that long (VICTORY_STALL_STACKS)"
    );
    let started = std::thread::Builder::new()
        .name("victory-stall-watch".into())
        .spawn(move || Watch::new(settings, file, symbols, progress).run());
    if let Err(error) = started {
        tracing::warn!(%error, "stall sampler: its thread did not start");
    }
}

/// One thread as a sample saw it.
struct Seen {
    id: u32,
    /// Processor time (kernel, user), 100 ns.
    cpu: (u64, u64),
    /// How long taking its stack took (suspend, registers, copy, resume).
    took: Duration,
    frames: Vec<u64>,
    priority: (i32, i32),
    /// Why there is no stack, when there is none.
    missing: Option<String>,
}

/// The stall being sampled.
struct Stall {
    number: u32,
    /// When the frame count last moved, and its value then.
    since: Instant,
    since_wall: SystemTime,
    frames: u64,
    samples: u32,
    next: Instant,
    /// The last sample's stacks and processor times by thread.
    last: HashMap<u32, (Vec<u64>, (u64, u64))>,
    /// The last sample's context switch counts by thread.
    last_switches: HashMap<u32, u32>,
    /// Every address seen in it, for the names at its end.
    addresses: BTreeSet<u64>,
    /// The process's page faults and processor time at the first sample.
    first_counters: Counters,
    /// How long this sample's kernel snapshot (states, wait reasons) took.
    states_took: Duration,
}

#[derive(Clone, Copy, Default)]
struct Counters {
    faults: u64,
    /// Hard faults (from the kernel's snapshot; 0 when it failed).
    hard: u64,
    working_set: u64,
    private: u64,
    /// Processor time of the whole process, 100 ns.
    cpu: u64,
}

struct Watch {
    settings: Settings,
    file: std::fs::File,
    symbols: bool,
    progress: fn() -> u64,
    stalls: u32,
    /// The kernel's snapshot of every process, kept between samples so a
    /// stall seldom needs a new allocation.
    snapshot: Vec<u64>,
    /// This sample's thread states by id: state and wait reason.
    states: HashMap<u32, (u32, u32)>,
    /// This sample's context switch counts by thread id (from the same
    /// snapshot: who ran, without stopping anyone).
    switches: HashMap<u32, u32>,
    /// This sample's thread names and start addresses (looked up at each
    /// sample: ids are reused, and `procmem` makes a thread every 5 s).
    known: HashMap<u32, (String, String)>,
    /// The helpers that take the stacks.
    takers: Takers,
    /// How long one thread's stack is waited for.
    wait: Duration,
}

impl Watch {
    fn new(settings: Settings, file: std::fs::File, symbols: bool, progress: fn() -> u64) -> Watch {
        Watch {
            settings,
            file,
            symbols,
            progress,
            stalls: 0,
            snapshot: vec![0; 1 << 18],
            states: HashMap::new(),
            switches: HashMap::new(),
            known: HashMap::new(),
            takers: Takers::start(Duration::ZERO),
            wait: WAIT_PER_THREAD,
        }
    }

    fn run(mut self) {
        let mut count = (self.progress)();
        let mut moved = (Instant::now(), SystemTime::now());
        let mut stall: Option<Stall> = None;
        self.take_states();
        let mut warmed = Instant::now();
        loop {
            std::thread::sleep(POLL);
            if stall.is_none() && warmed.elapsed() >= WARM {
                self.take_states();
                warmed = Instant::now();
            }
            let now = (self.progress)();
            if now != count {
                if let Some(stall) = stall.take() {
                    self.ended(stall, now);
                }
                count = now;
                moved = (Instant::now(), SystemTime::now());
                continue;
            }
            // Nothing presented yet: the start, not a stall.
            if count == 0 || moved.0.elapsed() < self.settings.after {
                continue;
            }
            if let Some(s) = stall.as_mut() {
                if s.samples < self.settings.samples && Instant::now() >= s.next {
                    self.sample(s);
                }
            } else if self.stalls < self.settings.stalls {
                self.stalls += 1;
                let mut s = Stall {
                    number: self.stalls,
                    since: moved.0,
                    since_wall: moved.1,
                    frames: count,
                    samples: 0,
                    next: Instant::now(),
                    last: HashMap::new(),
                    last_switches: HashMap::new(),
                    addresses: BTreeSet::new(),
                    first_counters: Counters { hard: self.take_states(), ..counters() },
                    states_took: Duration::ZERO,
                };
                self.sample(&mut s);
                stall = Some(s);
            }
        }
    }

    /// Takes every other thread's stack and writes them.
    fn sample(&mut self, stall: &mut Stall) {
        stall.samples += 1;
        let began = Instant::now();
        let wall = SystemTime::now();
        // States first: nothing suspended, nothing waited for.
        let hard = self.take_states();
        stall.states_took = began.elapsed();
        let before = Counters { hard, ..counters() };
        // Title thread notices running now (lock-free slots, read before any
        // thread is stopped).
        let notices = crate::threads::notices();
        // What the helpers still out brought since the last pass.
        self.takers.drain(Duration::ZERO);
        let mut ids = other_threads();
        ids.retain(|id| !is_helper(*id));
        ids.sort_by_key(|id| order_of(self.states.get(id)));
        let mut seen = Vec::with_capacity(ids.len());
        let mut handles = Vec::with_capacity(ids.len());
        // The stacks first, all of them, each by a helper and waited for
        // `self.wait` at most; names (which the system allocates) and modules
        // after.
        for &id in &ids {
            // SAFETY: opens a thread of our own process (to read, never to stop).
            let thread = unsafe { OpenThread(THREAD_QUERY_INFORMATION, 0, id) };
            if thread.is_null() {
                continue;
            }
            let cpu = thread_cpu(thread);
            handles.push((id, thread));
            seen.push(match self.takers.take(stall.number, stall.samples, id, self.wait) {
                Got::Stack { frames, priority, took } => Seen { id, cpu, took, frames, priority, missing: None },
                Got::Missing(why) => {
                    Seen { id, cpu, took: Duration::ZERO, frames: Vec::new(), priority: (0, 0), missing: Some(why) }
                }
            });
        }
        let after = Counters { hard, ..counters() };
        let walked = began.elapsed();
        self.known.clear();
        for (id, thread) in handles {
            self.known.insert(id, (name_of(thread), locate(start_of(thread))));
            // SAFETY: opened above.
            unsafe { CloseHandle(thread) };
        }
        let late = std::mem::take(&mut self.takers.late);
        let mut text = self.describe(stall, &seen, wall, walked, before, after, &late);
        // After the "process:" line (the header and it are the first two lines).
        // (`describe` starts with an empty line.)
        let at = text.match_indices('\n').nth(2).map_or(text.len(), |(i, _)| i + 1);
        text.insert_str(at, &notices_text(&notices, wall));
        let _ = self.file.write_all(text.as_bytes());
        let _ = self.file.flush();
        stall.next = Instant::now() + self.settings.every;
        stall.last = seen.into_iter().map(|s| (s.id, (s.frames, s.cpu))).collect();
        stall.last_switches = self.switches.clone();
    }

    fn describe(
        &self,
        stall: &mut Stall,
        seen: &[Seen],
        wall: SystemTime,
        walked: Duration,
        before: Counters,
        after: Counters,
        late: &[Taken],
    ) -> String {
        use std::fmt::Write as _;
        let still = wall.duration_since(stall.since_wall).unwrap_or_default();
        let first = stall.first_counters;
        let mut out = String::with_capacity(64 * 1024);
        let _ = writeln!(
            out,
            "\n=== stall {} sample {}: {} (UTC); no frame presented since {} ({} ms; {} frames presented before); \
             {} threads taken in {} ms; thread states read in {} ms",
            stall.number,
            stall.samples,
            utc(wall),
            utc(stall.since_wall),
            still.as_millis(),
            stall.frames,
            seen.len(),
            walked.as_millis(),
            stall.states_took.as_millis()
        );
        let _ = writeln!(
            out,
            "process: page faults {} (+{} since this stall's first sample, +{} while this one was taken), hard faults {} \
             (+{} since the first sample), working set {} MB, private {} MB, processor time +{} ms since the first sample",
            after.faults,
            after.faults.saturating_sub(first.faults),
            after.faults.saturating_sub(before.faults),
            after.hard,
            after.hard.saturating_sub(first.hard),
            after.working_set >> 20,
            after.private >> 20,
            after.cpu.saturating_sub(first.cpu) / 10_000
        );
        // Busiest first since the last sample (or by their whole time at the first).
        let mut order: Vec<&Seen> = seen.iter().collect();
        let ran = |s: &Seen| {
            let total = s.cpu.0 + s.cpu.1;
            total.saturating_sub(stall.last.get(&s.id).map_or(0, |(_, (k, u))| k + u))
        };
        order.sort_by_key(|s| std::cmp::Reverse(ran(s)));
        for s in order {
            let (name, start) = self.known.get(&s.id).map_or(("", ""), |(n, a)| (n.as_str(), a.as_str()));
            let previous = stall.last.get(&s.id);
            let cpu_note = match previous {
                Some((_, (k, u))) => format!(
                    "ran {} ms since the last sample ({} ms in the kernel)",
                    (s.cpu.0 + s.cpu.1).saturating_sub(k + u) / 10_000,
                    s.cpu.0.saturating_sub(*k) / 10_000
                ),
                None => format!("ran {} ms in all", (s.cpu.0 + s.cpu.1) / 10_000),
            };
            let switch_note = match (self.switches.get(&s.id), stall.last_switches.get(&s.id)) {
                (Some(now), Some(then)) => format!("; {} context switches since the last sample", now.wrapping_sub(*then)),
                (Some(now), None) => format!("; {now} context switches in all"),
                _ => String::new(),
            };
            // Priority and timing come with the stack; without one, unknown.
            let taken = match s.missing {
                None => format!("priority {} (base {}); ", s.priority.0, s.priority.1),
                Some(_) => String::new(),
            };
            let took = match s.missing {
                None => format!("; stack taken in {} us", s.took.as_micros()),
                Some(_) => String::new(),
            };
            let _ = writeln!(
                out,
                "thread {} \"{name}\" start {start} {}; {taken}{cpu_note}{switch_note}{took}",
                s.id,
                self.states.get(&s.id).map_or_else(|| "state unknown".to_owned(), |&(state, reason)| state_text(state, reason)),
            );
            if previous.is_some_and(|(frames, _)| *frames == s.frames) && !s.frames.is_empty() {
                let _ = writeln!(out, "  (the same stack as the last sample, {} frames)", s.frames.len());
                continue;
            }
            if s.frames.is_empty() {
                match &s.missing {
                    Some(why) => {
                        let _ = writeln!(out, "  (no stack: {why})");
                    }
                    None => {
                        let _ = writeln!(out, "  (no stack: the thread could not be suspended or read)");
                    }
                }
            }
            for (i, &pc) in s.frames.iter().enumerate() {
                stall.addresses.insert(pc);
                let _ = writeln!(out, "  #{i:<2} {:#x} {}", pc, locate(pc as usize));
            }
        }
        self.write_late(stall, late, &mut out);
        out
    }

    /// The stacks that came after their pass went on (threads that could
    /// not be stopped in time: they were stopped as soon as they could be,
    /// so the stack is where the thread was when it left the kernel).
    fn write_late(&self, stall: &mut Stall, late: &[Taken], out: &mut String) {
        use std::fmt::Write as _;
        for t in late {
            let name = self.known.get(&t.id).map_or("", |(n, _)| n.as_str());
            let _ = writeln!(
                out,
                "late stack of thread {} \"{name}\", asked at stall {} sample {}: taken {} ms after it was asked; priority {} (base {})",
                t.id,
                t.stall,
                t.sample,
                t.took.as_millis(),
                t.priority.0,
                t.priority.1
            );
            if t.frames.is_empty() {
                let _ = writeln!(out, "  (no stack: the thread could not be suspended or read, or it ended)");
            }
            for (i, &pc) in t.frames.iter().enumerate() {
                stall.addresses.insert(pc);
                let _ = writeln!(out, "  #{i:<2} {:#x} {}", pc, locate(pc as usize));
            }
        }
    }

    /// The frames moved again: how long they stood, and the names.
    fn ended(&mut self, mut stall: Stall, frames: u64) {
        let still = stall.since.elapsed();
        // The threads that could not be stopped can be now: their stacks
        // come back (a second at most).
        self.takers.drain(Duration::from_secs(1));
        let late = std::mem::take(&mut self.takers.late);
        let mut out = format!(
            "\n=== stall {} ended: {} (UTC), frames presented again after {} ms ({} -> {}), {} samples\n",
            stall.number,
            utc(SystemTime::now()),
            still.as_millis(),
            stall.frames,
            frames,
            stall.samples
        );
        self.write_late(&mut stall, &late, &mut out);
        let notices = crate::threads::notices();
        out.push_str(&notices_text(&notices, SystemTime::now()));
        if self.symbols && !stall.addresses.is_empty() {
            let began = Instant::now();
            match names() {
                Some(names) => {
                    use std::fmt::Write as _;
                    let _ = writeln!(out, "names of stall {}'s frames (address module+offset = function):", stall.number);
                    for &pc in &stall.addresses {
                        if let Some(name) = names.name(pc) {
                            let _ = writeln!(out, "  {pc:#x} {} = {name}", locate(pc as usize));
                        }
                    }
                    let _ = writeln!(out, "(named in {} ms)", began.elapsed().as_millis());
                }
                None => out.push_str("(no names: the system's symbol library did not load)\n"),
            }
        }
        let _ = self.file.write_all(out.as_bytes());
        let _ = self.file.flush();
        tracing::warn!(
            stall = stall.number,
            since = %utc(stall.since_wall),
            still_ms = still.as_millis() as u64,
            samples = stall.samples,
            longest_thread_notice_ms = notices.longest_ms,
            thread_notices_over_50ms = notices.slow,
            "stall sampler: no frame was presented for this long; every thread's stack is in the stalls file"
        );
    }
}

/// How long one thread's stack is waited for before the pass goes on to the
/// next thread (its stack is then written when it comes).
const WAIT_PER_THREAD: Duration = Duration::from_millis(100);

/// Helper threads that take the stacks, made when the sampler starts:
/// making a thread during a stall maps its stack, which may wait for the
/// very lock that is held. One that waits for a thread that cannot be
/// stopped stays with it; the others go on.
const HELPERS: usize = 8;

/// A stack asked of a helper.
struct Job {
    stall: u32,
    sample: u32,
    id: u32,
    asked: Instant,
}

/// A stack a helper took.
struct Taken {
    helper: usize,
    stall: u32,
    sample: u32,
    id: u32,
    frames: Vec<u64>,
    priority: (i32, i32),
    /// From the ask to the resume.
    took: Duration,
}

/// The helpers, and what each still works on.
struct Takers {
    jobs: Vec<std::sync::mpsc::Sender<Job>>,
    done: std::sync::mpsc::Receiver<Taken>,
    /// Per helper: the thread it still waits for, and since when.
    busy: Vec<Option<(u32, u32, u32, Instant)>>,
    /// The helpers' own thread ids (the sampler skips every helper's,
    /// through `HELPER_IDS`; these are this pool's, for its tests).
    #[cfg_attr(not(test), allow(dead_code))]
    ids: Vec<u32>,
    /// Stacks that came after their pass went on.
    late: Vec<Taken>,
}

/// What came of asking for one thread's stack.
enum Got {
    Stack { frames: Vec<u64>, priority: (i32, i32), took: Duration },
    /// Not taken; why.
    Missing(String),
}

impl Takers {
    /// `delay`: each helper waits this long before it takes a stack (zero
    /// but in tests).
    fn start(delay: Duration) -> Takers {
        let (done_tx, done) = std::sync::mpsc::channel();
        let (id_tx, id_rx) = std::sync::mpsc::channel();
        let mut jobs = Vec::new();
        for helper in 0..HELPERS {
            let (job_tx, job_rx) = std::sync::mpsc::channel::<Job>();
            let done_tx = done_tx.clone();
            let id_tx = id_tx.clone();
            let started = std::thread::Builder::new()
                .name(format!("victory-stall-take-{helper}"))
                .spawn(move || take_on(helper, job_rx, done_tx, id_tx, delay));
            if started.is_ok() {
                jobs.push(job_tx);
            }
        }
        drop(id_tx);
        let ids = (0..jobs.len()).filter_map(|_| id_rx.recv_timeout(Duration::from_secs(2)).ok()).collect();
        Takers {
            busy: vec![None; jobs.len()],
            jobs,
            done,
            ids,
            late: Vec::new(),
        }
    }

    /// Collects what the helpers that went on waiting brought since, waiting
    /// at most `wait` for those still out.
    fn drain(&mut self, wait: Duration) {
        let until = Instant::now() + wait;
        while self.busy.iter().any(Option::is_some) {
            let left = until.saturating_duration_since(Instant::now());
            match self.done.recv_timeout(left) {
                Ok(taken) => {
                    self.busy[taken.helper] = None;
                    self.late.push(taken);
                }
                Err(_) => break,
            }
        }
    }

    /// Thread `id`'s stack, waited for at most `wait`.
    fn take(&mut self, stall: u32, sample: u32, id: u32, wait: Duration) -> Got {
        if let Some((s, n, _, asked)) = self.busy.iter().flatten().find(|b| b.2 == id) {
            return Got::Missing(format!(
                "not asked again: a helper has waited {} ms for this thread's stack, asked at stall {s} sample {n}",
                asked.elapsed().as_millis()
            ));
        }
        let Some(helper) = self.busy.iter().position(Option::is_none) else {
            return Got::Missing(format!(
                "not taken: all {} helpers still wait for threads that could not be stopped",
                self.busy.len()
            ));
        };
        let asked = Instant::now();
        if self.jobs[helper].send(Job { stall, sample, id, asked }).is_err() {
            return Got::Missing("not taken: its helper is gone".to_owned());
        }
        self.busy[helper] = Some((stall, sample, id, asked));
        let until = asked + wait;
        loop {
            match self.done.recv_timeout(until.saturating_duration_since(Instant::now())) {
                Ok(taken) => {
                    self.busy[taken.helper] = None;
                    if (taken.stall, taken.sample, taken.id) == (stall, sample, id) {
                        return Got::Stack { frames: taken.frames, priority: taken.priority, took: taken.took };
                    }
                    self.late.push(taken);
                }
                Err(_) => {
                    return Got::Missing(format!(
                        "not stopped within {} ms (most likely inside the kernel with its APCs off: it holds or \
                         waits for a kernel lock, or faults); its stack is written when it comes",
                        wait.as_millis()
                    ));
                }
            }
        }
    }
}

/// Every helper's thread id, of every sampler in the process: a helper is
/// never sampled (two helpers that suspend each other would both stay
/// suspended). Locked only before and after a pass, never during one.
static HELPER_IDS: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

fn is_helper(id: u32) -> bool {
    HELPER_IDS.lock().map_or(false, |all| all.contains(&id))
}

/// A helper: takes the stacks it is asked for, one at a time, until the
/// sampler is gone.
fn take_on(
    helper: usize,
    jobs: std::sync::mpsc::Receiver<Job>,
    done: std::sync::mpsc::Sender<Taken>,
    id: std::sync::mpsc::Sender<u32>,
    delay: Duration,
) {
    use windows_sys::Win32::System::Threading::GetCurrentThreadId;
    crate::stacks::touch_copy();
    // SAFETY: plain query.
    let me = unsafe { GetCurrentThreadId() };
    if let Ok(mut all) = HELPER_IDS.lock() {
        all.push(me);
    }
    let _ = id.send(me);
    drop(id);
    while let Ok(job) = jobs.recv() {
        if !delay.is_zero() {
            std::thread::sleep(delay);
        }
        // SAFETY: opens a thread of our own process.
        let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, job.id) };
        let (frames, priority) = if thread.is_null() {
            (Vec::new(), (0, 0))
        } else {
            let (frames, (priority, base, _)) = frames_of(thread);
            // SAFETY: opened above.
            unsafe { CloseHandle(thread) };
            (frames, (priority, base))
        };
        let taken = Taken {
            helper,
            stall: job.stall,
            sample: job.sample,
            id: job.id,
            frames,
            priority,
            took: job.asked.elapsed(),
        };
        if done.send(taken).is_err() {
            break;
        }
    }
    // The sampler is gone (tests): the id may be reused by another thread.
    if let Ok(mut all) = HELPER_IDS.lock() {
        all.retain(|&id| id != me);
    }
}

/// The order threads are asked for in a pass: those running or ready first
/// (one of them may hold what the others wait for: its stack is asked first,
/// and comes when it can be stopped), then those waiting in user mode or on
/// objects, and last those waiting for a kernel lock or a page (they can seldom
/// be stopped, and the pool of helpers is small).
fn order_of(state: Option<&(u32, u32)>) -> u8 {
    match state {
        Some(&(1..=3 | 7, _)) => 0,
        Some(&(5, 1 | 2 | 8 | 9 | 10 | 18 | 19 | 27 | 28 | 29 | 34 | 35 | 39)) => 2,
        _ => 1,
    }
}

impl Watch {
    /// Every thread's state and wait reason now, into `self.states`; the
    /// process's hard faults (0 when the kernel's snapshot failed).
    fn take_states(&mut self) -> u64 {
        use windows_sys::Wdk::System::SystemInformation::{NtQuerySystemInformation, SystemProcessInformation};
        const TOO_SMALL: i32 = 0xC000_0004_u32 as i32;
        self.states.clear();
        self.switches.clear();
        let mut status = TOO_SMALL;
        for _ in 0..4 {
            let mut needed = 0u32;
            let bytes = (self.snapshot.len() * 8).min(u32::MAX as usize) as u32;
            // SAFETY: a buffer of `bytes` bytes, 8-aligned, that the call fills.
            status = unsafe {
                NtQuerySystemInformation(SystemProcessInformation, self.snapshot.as_mut_ptr().cast(), bytes, &mut needed)
            };
            if status != TOO_SMALL {
                break;
            }
            // Room for what is asked and for processes started since.
            self.snapshot = vec![0; (needed as usize / 8 + 1) * 2];
        }
        if status < 0 {
            return 0;
        }
        // SAFETY: the buffer's own bytes, read as bytes.
        let all = unsafe { std::slice::from_raw_parts(self.snapshot.as_ptr().cast::<u8>(), self.snapshot.len() * 8) };
        let (hard, threads) = threads_of(all, std::process::id() as usize);
        for (id, state, reason, switches) in threads {
            self.states.insert(id, (state, reason));
            self.switches.insert(id, switches);
        }
        hard
    }
}

/// From a `SystemProcessInformation` snapshot: process `pid`'s hard faults,
/// and each of its threads' id, state, wait reason and context switches.
/// Layouts (x64):
/// `SYSTEM_PROCESS_INFORMATION` is 256 bytes (next entry at 0, threads at 4,
/// hard faults at 16, process id at 80) and is followed by its threads'
/// `SYSTEM_THREAD_INFORMATION`, 80 bytes each (thread id at 48, context
/// switches at 64, state at 68, wait reason at 72).
fn threads_of(all: &[u8], pid: usize) -> (u64, Vec<(u32, u32, u32, u32)>) {
    const PROCESS: usize = 256;
    const THREAD: usize = 80;
    let u32_at = |at: usize| all.get(at..at + 4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap_or_default()));
    let u64_at = |at: usize| all.get(at..at + 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap_or_default()));
    let mut at = 0usize;
    loop {
        if at + PROCESS > all.len() {
            return (0, Vec::new());
        }
        if u64_at(at + 80) as usize == pid {
            let count = u32_at(at + 4) as usize;
            let threads = (0..count)
                .map(|i| at + PROCESS + i * THREAD)
                .take_while(|t| t + THREAD <= all.len())
                .map(|t| (u64_at(t + 48) as u32, u32_at(t + 68), u32_at(t + 72), u32_at(t + 64)))
                .collect();
            return (u64::from(u32_at(at + 16)), threads);
        }
        let next = u32_at(at) as usize;
        if next == 0 {
            return (0, Vec::new());
        }
        at += next;
    }
}

/// `Waiting (WrPushLock)`, `Running`: a thread's state (`KTHREAD_STATE`)
/// and, when it waits, why (`KWAIT_REASON`).
fn state_text(state: u32, reason: u32) -> String {
    const STATES: [&str; 10] = [
        "Initialized",
        "Ready",
        "Running",
        "Standby",
        "Terminated",
        "Waiting",
        "Transition",
        "DeferredReady",
        "GateWait",
        "WaitingForProcessInSwap",
    ];
    const REASONS: [&str; 42] = [
        "Executive",
        "FreePage",
        "PageIn",
        "PoolAllocation",
        "DelayExecution",
        "Suspended",
        "UserRequest",
        "WrExecutive",
        "WrFreePage",
        "WrPageIn",
        "WrPoolAllocation",
        "WrDelayExecution",
        "WrSuspended",
        "WrUserRequest",
        "WrSpare0",
        "WrQueue",
        "WrLpcReceive",
        "WrLpcReply",
        "WrVirtualMemory",
        "WrPageOut",
        "WrRendezvous",
        "WrKeyedEvent",
        "WrTerminated",
        "WrProcessInSwap",
        "WrCpuRateControl",
        "WrCalloutStack",
        "WrKernel",
        "WrResource",
        "WrPushLock",
        "WrMutex",
        "WrQuantumEnd",
        "WrDispatchInt",
        "WrPreempted",
        "WrYieldExecution",
        "WrFastMutex",
        "WrGuardedMutex",
        "WrRundown",
        "WrAlertByThreadId",
        "WrDeferredPreempt",
        "WrPhysicalFault",
        "WrIoRing",
        "WrMdlCache",
    ];
    let name = STATES.get(state as usize).map_or_else(|| format!("state {state}"), |s| (*s).to_owned());
    if state == 5 {
        let why = REASONS.get(reason as usize).map_or_else(|| format!("reason {reason}"), |r| (*r).to_owned());
        format!("{name} ({why})")
    } else {
        name
    }
}

fn thread_cpu(thread: HANDLE) -> (u64, u64) {
    // SAFETY: zeroed is a valid FILETIME; the call writes them.
    let mut t: [FILETIME; 4] = unsafe { std::mem::zeroed() };
    let [a, b, c, d] = &mut t;
    // SAFETY: an open thread and the structures above.
    unsafe { GetThreadTimes(thread, a, b, c, d) };
    (ticks(&t[2]), ticks(&t[3]))
}

fn ticks(f: &FILETIME) -> u64 {
    u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime)
}

fn counters() -> Counters {
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    // SAFETY: zeroed is a valid FILETIME; the call writes them.
    let mut t: [FILETIME; 4] = unsafe { std::mem::zeroed() };
    let [a, b, k, u] = &mut t;
    // SAFETY: our own process and the structures above.
    unsafe { GetProcessTimes(GetCurrentProcess(), a, b, k, u) };
    Counters {
        faults: u64::from(c.PageFaultCount),
        hard: 0,
        working_set: c.WorkingSetSize as u64,
        private: c.PagefileUsage as u64,
        cpu: ticks(&t[2]) + ticks(&t[3]),
    }
}

/// One line on the title's thread notices (`DLL_THREAD_ATTACH`/`DETACH`,
/// run under the loader lock at every thread's start and end): so far, the
/// longest, and those running at `now`.
fn notices_text(n: &crate::threads::Notices, now: SystemTime) -> String {
    let at = |ms: u64| UNIX_EPOCH + Duration::from_millis(ms);
    let what = |end: bool| if end { "end" } else { "start" };
    let longest = if n.count == 0 {
        String::new()
    } else if n.longest.2 == 0 {
        ", none took 1 ms or more".to_owned()
    } else {
        format!(
            ", longest {} ms (thread {}'s {}, done at {})",
            n.longest_ms,
            n.longest.0,
            what(n.longest.1),
            utc(at(n.longest.2))
        )
    };
    let running = if n.now.is_empty() {
        "none".to_owned()
    } else {
        n.now
            .iter()
            .map(|&(id, end, began)| {
                format!(
                    "thread {id}'s {} for {} ms (since {})",
                    what(end),
                    now.duration_since(at(began)).map_or(0, |d| d.as_millis()),
                    utc(at(began))
                )
            })
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!(
        "title thread notices (a thread's start or end, under the loader lock): {} so far, {} over {} ms{longest}; \
         running now: {running}\n",
        n.count,
        n.slow,
        crate::threads::SLOW_NOTICE,
    )
}

/// `hh:mm:ss.mmm` of a time, UTC (the play log's clock).
fn utc(at: SystemTime) -> String {
    let ms = at.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
    let s = ms / 1000;
    format!("{:02}:{:02}:{:02}.{:03}", s / 3600 % 24, s / 60 % 60, s % 60, ms % 1000)
}

/// The system's symbol library, loaded the first time names are wanted
/// (after a stall, never during one), from System32 only.
struct Names {
    from_address: unsafe extern "system" fn(HANDLE, u64, *mut u64, *mut u8) -> i32,
    process: HANDLE,
}

// SAFETY: the process pseudo handle and a function of a library never
// unloaded; used from the watchdog's thread alone.
unsafe impl Send for Names {}
// SAFETY: as above.
unsafe impl Sync for Names {}

fn names() -> Option<&'static Names> {
    static NAMES: std::sync::OnceLock<Option<Names>> = std::sync::OnceLock::new();
    NAMES.get_or_init(Names::load).as_ref()
}

impl Names {
    fn load() -> Option<Names> {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LOAD_LIBRARY_SEARCH_SYSTEM32, LoadLibraryExA};
        type Initialize = unsafe extern "system" fn(HANDLE, *const u16, i32) -> i32;
        type Options = unsafe extern "system" fn(u32) -> u32;
        type FromAddress = unsafe extern "system" fn(HANDLE, u64, *mut u64, *mut u8) -> i32;
        // SAFETY: the system's own library and functions, by their names and
        // signatures (as `victory_gpu::timeline::report` loads them).
        unsafe {
            let module = LoadLibraryExA(c"dbghelp.dll".as_ptr().cast(), std::ptr::null_mut(), LOAD_LIBRARY_SEARCH_SYSTEM32);
            if module.is_null() {
                return None;
            }
            let options: Options = std::mem::transmute(GetProcAddress(module, c"SymSetOptions".as_ptr().cast())?);
            let initialize: Initialize = std::mem::transmute(GetProcAddress(module, c"SymInitializeW".as_ptr().cast())?);
            let from_address: FromAddress = std::mem::transmute(GetProcAddress(module, c"SymFromAddr".as_ptr().cast())?);
            let process = GetCurrentProcess();
            // Undecorated names, loaded when asked for, no dialogs, no prompts
            // (SYMOPT_UNDNAME | DEFERRED_LOADS | FAIL_CRITICAL_ERRORS | NO_PROMPTS).
            options(0x2 | 0x4 | 0x200 | 0x8_0000);
            // Beside the program only: a search path given here replaces
            // `_NT_SYMBOL_PATH`, so no symbol server is asked. (It fails if a
            // backtrace initialised the library before; it is usable then.)
            let beside = std::env::current_exe().ok().and_then(|p| Some(p.parent()?.to_path_buf())).unwrap_or_default();
            let beside: Vec<u16> = std::os::windows::ffi::OsStrExt::encode_wide(beside.as_os_str()).chain([0]).collect();
            initialize(process, beside.as_ptr(), 1);
            Some(Names { from_address, process })
        }
    }

    /// `function+0xoffset` for a return address (looked up one byte back,
    /// in the call).
    fn name(&self, address: u64) -> Option<String> {
        // `SYMBOL_INFO`: 88 bytes with the name's first character at 84.
        const NAME: usize = 84;
        const ROOM: usize = 512;
        let mut info = [0u64; (NAME + ROOM) / 8 + 1];
        let at = info.as_mut_ptr().cast::<u8>();
        let mut off = 0u64;
        // SAFETY: a buffer of the structure's size and the name's, its size
        // fields set as asked.
        unsafe {
            at.cast::<u32>().write(88);
            at.add(80).cast::<u32>().write(ROOM as u32);
            if (self.from_address)(self.process, address.saturating_sub(1), &mut off, at) == 0 {
                return None;
            }
            let name = std::ffi::CStr::from_ptr(at.add(NAME).cast());
            Some(format!("{}+{:#x}", name.to_string_lossy(), off + 1))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_as_documented() {
        assert_eq!(settings(None), None);
        assert_eq!(settings(Some("")), None);
        assert_eq!(settings(Some("0")), None);
        assert_eq!(settings(Some("1")), Some(DEFAULTS));
        assert_eq!(settings(Some("on")), Some(DEFAULTS));
        let s = settings(Some("2500,3,2,500")).unwrap();
        assert_eq!(s, Settings { after: Duration::from_millis(2500), stalls: 3, samples: 2, every: Duration::from_millis(500) });
        let s = settings(Some("20,x")).unwrap();
        assert_eq!(s.after, Duration::from_millis(100), "a wait under 100 ms is 100 ms");
        assert_eq!(s.stalls, DEFAULTS.stalls, "an unreadable part keeps its default");
    }

    #[test]
    fn the_file_lies_beside_the_play_log() {
        let fallback = Path::new(r"C:\temp\stalls.txt");
        assert_eq!(
            file_beside(Some(Path::new(r"C:\x\logs\victory-20261201-061206-35836.log")), fallback),
            Path::new(r"C:\x\logs\victory-20261201-061206-35836.stalls.txt")
        );
        assert_eq!(file_beside(None, fallback), fallback);
    }

    #[test]
    fn states_read_as_the_kernel_names_them() {
        assert_eq!(state_text(5, 28), "Waiting (WrPushLock)");
        assert_eq!(state_text(5, 37), "Waiting (WrAlertByThreadId)");
        assert_eq!(state_text(2, 0), "Running");
        assert_eq!(state_text(5, 99), "Waiting (reason 99)");
    }

    /// This process's snapshot finds this thread running and a thread
    /// parked on a channel waiting; a buffer too small grows.
    #[test]
    fn the_kernels_snapshot_finds_this_processs_threads() {
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        let (id_tx, id_rx) = std::sync::mpsc::channel();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::spawn(move || {
            // SAFETY: plain query.
            id_tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            stop_rx.recv().ok();
        });
        let id = id_rx.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        let mut watch = Watch::new(DEFAULTS, tempfile::tempfile().unwrap(), false, || 0);
        watch.snapshot = vec![0; 16];
        watch.take_states();
        // SAFETY: plain query.
        let me = unsafe { GetCurrentThreadId() };
        assert_eq!(watch.states.get(&me).map(|s| s.0), Some(2), "this thread runs: {:?}", watch.states);
        let parked_state = watch.states.get(&id).copied();
        assert_eq!(parked_state.map(|s| s.0), Some(5), "{:?}", watch.states);
        assert!(watch.snapshot.len() > 16, "a small buffer grows");
        assert!(watch.switches.get(&id).is_some_and(|&n| n > 0), "a thread that ran was switched to: {:?}", watch.switches);
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
        println!("parked thread: {}", parked_state.map_or_else(String::new, |(s, r)| state_text(s, r)));
    }

    /// A stack that does not come in time is given up on, the pass goes on,
    /// the thread is not asked for again while a helper still waits for it,
    /// and the stack is collected when it comes.
    #[test]
    fn a_thread_not_stopped_in_time_is_passed_and_its_stack_comes_late() {
        use windows_sys::Win32::System::Threading::GetCurrentThreadId;
        let (id_tx, id_rx) = std::sync::mpsc::channel();
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::spawn(move || {
            // SAFETY: plain query.
            id_tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            stop_rx.recv().ok();
        });
        let id = id_rx.recv().unwrap();
        // Each helper takes 300 ms to bring a stack; the pass waits 50 ms.
        let mut takers = Takers::start(Duration::from_millis(300));
        assert_eq!(takers.ids.len(), HELPERS, "every helper started");
        let at = Instant::now();
        let Got::Missing(why) = takers.take(1, 1, id, Duration::from_millis(50)) else {
            panic!("a stack 300 ms away came within 50 ms");
        };
        assert!(at.elapsed() < Duration::from_millis(250), "the pass went on after its wait");
        assert!(why.starts_with("not stopped within 50 ms"), "{why}");
        let Got::Missing(again) = takers.take(1, 2, id, Duration::from_millis(50)) else {
            panic!("asked again while a helper waits for it");
        };
        assert!(again.starts_with("not asked again"), "{again}");
        takers.drain(Duration::from_secs(2));
        assert_eq!(takers.late.len(), 1);
        let late = &takers.late[0];
        assert_eq!((late.stall, late.sample, late.id), (1, 1, id));
        assert!(late.took >= Duration::from_millis(300), "{:?}", late.took);
        assert!(late.frames.len() >= 3, "the late stack was taken: {:?}", late.frames);
        assert!(takers.busy.iter().all(Option::is_none), "every helper is free again");
        // Free helpers take stacks in time again.
        takers.late.clear();
        let Got::Stack { frames, .. } = takers.take(1, 3, id, Duration::from_secs(2)) else {
            panic!("a free helper did not bring the stack");
        };
        assert!(frames.len() >= 3);
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
    }

    /// When every helper is out, the rest of the pass is listed as not taken,
    /// at once, instead of waiting.
    #[test]
    fn with_every_helper_out_the_rest_are_listed_at_once() {
        let mut takers = Takers::start(Duration::from_millis(500));
        // Ids no thread has (thread ids are multiples of 4, and small).
        let none = 0xFFFF_FF00u32;
        for i in 0..HELPERS as u32 {
            assert!(matches!(takers.take(1, 1, none + 4 * i, Duration::ZERO), Got::Missing(_)));
        }
        let at = Instant::now();
        let Got::Missing(why) = takers.take(1, 1, none + 0xFC, Duration::from_secs(5)) else { panic!() };
        assert!(at.elapsed() < Duration::from_millis(100));
        assert!(why.contains("helpers still wait"), "{why}");
        takers.drain(Duration::from_secs(3));
        assert_eq!(takers.late.len(), HELPERS);
    }

    #[test]
    fn running_threads_are_asked_first_and_lock_waiters_last() {
        let running = order_of(Some(&(2, 0)));
        let user_wait = order_of(Some(&(5, 37)));
        let push_lock = order_of(Some(&(5, 28)));
        assert!(running < user_wait && user_wait < push_lock);
        assert_eq!(order_of(None), user_wait);
    }

    #[test]
    fn times_are_utc_of_day() {
        let at = UNIX_EPOCH + Duration::from_millis(((6 * 3600 + 14 * 60 + 9) * 1000 + 883) as u64);
        assert_eq!(utc(at), "06:14:09.883");
    }

    static SLOW_FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

    /// With helpers slower than the pass's wait, the sample lists the threads
    /// as not stopped in time, and their stacks are written late, at the
    /// next sample or at the stall's end.
    #[test]
    fn stacks_that_come_late_are_written_late() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("late.stalls.txt");
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
        let settings = Settings { after: Duration::from_millis(200), stalls: 1, samples: 2, every: Duration::from_millis(300) };
        let progress: fn() -> u64 = || SLOW_FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        let mut watch = Watch::new(settings, file, false, progress);
        watch.takers = Takers::start(Duration::from_millis(250));
        watch.wait = Duration::from_millis(20);
        let helpers = watch.takers.ids.clone();
        std::thread::spawn(move || watch.run());
        std::thread::sleep(Duration::from_millis(1200));
        SLOW_FRAMES.store(2, std::sync::atomic::Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(1600));
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("(no stack: not stopped within 20 ms"), "{text}");
        assert!(text.contains("late stack of thread"), "{text}");
        assert!(text.contains("=== stall 1 ended:"), "{text}");
        let ended = text.find("=== stall 1 ended:").unwrap();
        for id in helpers {
            assert!(!text[..ended].contains(&format!("thread {id} ")), "its own helpers are never sampled: {text}");
        }
        println!("{text}");
    }

    static FRAMES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

    /// A frame count that stands still makes a stall: every other thread's
    /// stack is written (this test's parked thread among them), and when the
    /// count moves the stall's end is written.
    #[test]
    fn a_still_frame_count_writes_every_threads_stack() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("t.stalls.txt");
        let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
        let parked = std::thread::Builder::new()
            .name("parked-for-the-test".into())
            .spawn(move || {
                stop_rx.recv().ok();
            })
            .unwrap();
        let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).unwrap();
        let settings = Settings { after: Duration::from_millis(200), stalls: 1, samples: 2, every: Duration::from_millis(200) };
        let progress: fn() -> u64 = || FRAMES.load(std::sync::atomic::Ordering::Relaxed);
        std::thread::spawn(move || Watch::new(settings, file, true, progress).run());
        // Two samples are asked for: under a full test run (other tests
        // busy) the second can come after a fixed 900 ms, so wait for it.
        let waited = Instant::now();
        while !std::fs::read_to_string(&path).unwrap().contains("=== stall 1 sample 2:")
            && waited.elapsed() < Duration::from_secs(15)
        {
            std::thread::sleep(Duration::from_millis(50));
        }
        FRAMES.store(2, std::sync::atomic::Ordering::Relaxed);
        // The ended block comes after the names, and the first naming after
        // a build loads the test's PDB cold (once over 400 ms): wait for it.
        let waited = Instant::now();
        while !std::fs::read_to_string(&path).unwrap().contains("=== stall 1 ended:")
            && waited.elapsed() < Duration::from_secs(15)
        {
            std::thread::sleep(Duration::from_millis(50));
        }
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("=== stall 1 sample 1:"), "{text}");
        assert!(text.contains("=== stall 1 sample 2:"), "{text}");
        assert!(text.contains("; thread states read in "), "{text}");
        assert!(text.contains("title thread notices (a thread's start or end, under the loader lock):"), "{text}");
        assert!(text.lines().nth(3).is_some_and(|l| l.starts_with("title thread notices")), "after the process line: {text}");
        assert!(text.contains("\"parked-for-the-test\""), "{text}");
        assert!(text.contains("the same stack as the last sample"), "{text}");
        assert!(text.contains("\"parked-for-the-test\" start") && text.contains("Waiting ("), "states are written: {text}");
        assert!(text.contains("=== stall 1 ended:"), "{text}");
        assert!(!text.contains("=== stall 2"), "one stall a run was asked for: {text}");
        assert!(text.contains("names of stall 1's frames") || text.contains("(no names"), "{text}");
        println!("{text}");
    }
}
