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
    /// Every address seen in it, for the names at its end.
    addresses: BTreeSet<u64>,
    /// The process's page faults and processor time at the first sample.
    first_counters: Counters,
}

#[derive(Clone, Copy, Default)]
struct Counters {
    faults: u64,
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
    /// This sample's thread names and start addresses (looked up at each
    /// sample: ids are reused, and `procmem` makes a thread every 5 s).
    known: HashMap<u32, (String, String)>,
}

impl Watch {
    fn new(settings: Settings, file: std::fs::File, symbols: bool, progress: fn() -> u64) -> Watch {
        Watch { settings, file, symbols, progress, stalls: 0, known: HashMap::new() }
    }

    fn run(mut self) {
        let mut count = (self.progress)();
        let mut moved = (Instant::now(), SystemTime::now());
        let mut stall: Option<Stall> = None;
        loop {
            std::thread::sleep(POLL);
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
                    addresses: BTreeSet::new(),
                    first_counters: counters(),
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
        let before = counters();
        let ids = other_threads();
        let mut seen = Vec::with_capacity(ids.len());
        let mut handles = Vec::with_capacity(ids.len());
        // The stacks first, all of them; names (which the system allocates)
        // and modules after.
        for &id in &ids {
            // SAFETY: opens a thread of our own process.
            let thread = unsafe { OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, id) };
            if thread.is_null() {
                continue;
            }
            let cpu = thread_cpu(thread);
            let at = Instant::now();
            let (frames, (priority, base, _)) = frames_of(thread);
            let took = at.elapsed();
            handles.push((id, thread));
            seen.push(Seen { id, cpu, took, frames, priority: (priority, base) });
        }
        let after = counters();
        let walked = began.elapsed();
        self.known.clear();
        for (id, thread) in handles {
            self.known.insert(id, (name_of(thread), locate(start_of(thread))));
            // SAFETY: opened above.
            unsafe { CloseHandle(thread) };
        }
        let text = self.describe(stall, &seen, wall, walked, before, after);
        let _ = self.file.write_all(text.as_bytes());
        let _ = self.file.flush();
        stall.next = Instant::now() + self.settings.every;
        stall.last = seen.into_iter().map(|s| (s.id, (s.frames, s.cpu))).collect();
    }

    fn describe(
        &self,
        stall: &mut Stall,
        seen: &[Seen],
        wall: SystemTime,
        walked: Duration,
        before: Counters,
        after: Counters,
    ) -> String {
        use std::fmt::Write as _;
        let still = wall.duration_since(stall.since_wall).unwrap_or_default();
        let first = stall.first_counters;
        let mut out = String::with_capacity(64 * 1024);
        let _ = writeln!(
            out,
            "\n=== stall {} sample {}: {} (UTC); no frame presented since {} ({} ms; {} frames presented before); \
             {} threads taken in {} ms",
            stall.number,
            stall.samples,
            utc(wall),
            utc(stall.since_wall),
            still.as_millis(),
            stall.frames,
            seen.len(),
            walked.as_millis()
        );
        let _ = writeln!(
            out,
            "process: page faults {} (+{} since this stall's first sample, +{} while this one was taken), working set {} MB, \
             private {} MB, processor time +{} ms since the first sample",
            after.faults,
            after.faults.saturating_sub(first.faults),
            after.faults.saturating_sub(before.faults),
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
            let _ = writeln!(
                out,
                "thread {} \"{name}\" start {start} priority {} (base {}); {cpu_note}; stack taken in {} us",
                s.id,
                s.priority.0,
                s.priority.1,
                s.took.as_micros()
            );
            if previous.is_some_and(|(frames, _)| *frames == s.frames) && !s.frames.is_empty() {
                let _ = writeln!(out, "  (the same stack as the last sample, {} frames)", s.frames.len());
                continue;
            }
            if s.frames.is_empty() {
                let _ = writeln!(out, "  (no stack: the thread could not be suspended or read)");
            }
            for (i, &pc) in s.frames.iter().enumerate() {
                stall.addresses.insert(pc);
                let _ = writeln!(out, "  #{i:<2} {:#x} {}", pc, locate(pc as usize));
            }
        }
        out
    }

    /// The frames moved again: how long they stood, and the names.
    fn ended(&mut self, stall: Stall, frames: u64) {
        let still = stall.since.elapsed();
        let mut out = format!(
            "\n=== stall {} ended: {} (UTC), frames presented again after {} ms ({} -> {}), {} samples\n",
            stall.number,
            utc(SystemTime::now()),
            still.as_millis(),
            stall.frames,
            frames,
            stall.samples
        );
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
            "stall sampler: no frame was presented for this long; every thread's stack is in the stalls file"
        );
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
        working_set: c.WorkingSetSize as u64,
        private: c.PagefileUsage as u64,
        cpu: ticks(&t[2]) + ticks(&t[3]),
    }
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
    fn times_are_utc_of_day() {
        let at = UNIX_EPOCH + Duration::from_millis(((6 * 3600 + 14 * 60 + 9) * 1000 + 883) as u64);
        assert_eq!(utc(at), "06:14:09.883");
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
        std::thread::sleep(Duration::from_millis(900));
        FRAMES.store(2, std::sync::atomic::Ordering::Relaxed);
        std::thread::sleep(Duration::from_millis(400));
        stop_tx.send(()).unwrap();
        parked.join().unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("=== stall 1 sample 1:"), "{text}");
        assert!(text.contains("=== stall 1 sample 2:"), "{text}");
        assert!(text.contains("\"parked-for-the-test\""), "{text}");
        assert!(text.contains("the same stack as the last sample"), "{text}");
        assert!(text.contains("=== stall 1 ended:"), "{text}");
        assert!(!text.contains("=== stall 2"), "one stall a run was asked for: {text}");
        assert!(text.contains("names of stall 1's frames") || text.contains("(no names"), "{text}");
        println!("{text}");
    }
}
