//! Live settings: the layer's `VICTORY_*` switches and number settings changed while the
//! title runs, for feedback on performance and picture without a new build or a restart.
//!
//! `VICTORY_LIVE_FILE=<file>`: a text file the layer reads again whenever it changes (it
//! looks every 100 ms). Each line is one setting, as the environment would give it:
//!
//! ```text
//! # comments and blank lines are left alone
//! VICTORY_SPANS_QUICK=1
//! VICTORY_AMBIENT=0.8
//! -VICTORY_KEEP_SHOWN        (as if the variable were not set at all)
//! ```
//!
//! A setting the file names wins over the environment the run started with, for as long as
//! its line is there; a line taken out gives the start value back. Only the places that read
//! their switch through this module see a change: the `toggled!` and `asked_for!` switches,
//! `switch::on`, and the switches read once into a `OnceLock` (`live_once!`). The others
//! (and the translator's, whose translations are cached by them) stay as they started; the
//! log says which of the names given no live reader has read yet.
//!
//! Not every switch is safe to change mid-run: some pick a layout at start that later code
//! counts on. The switches `VICTORY_AB` flips (`ab.rs`) are; for the others the log line of a
//! change says it has not been proven. A crash costs a restart, as before.
//!
//! What a change did: the frames between two changes are summed up in the play log
//! (`live: stretch ...`, mean, median and nine tenths of the frame times, draws a frame), and
//! every second `<file>.stats` is written over with the last second and the stretch so far,
//! one line of JSON, for tools (`analysis\automation\live.py`).
//!
//! The F1 menu puts its changes here too (`menu_set`), so its settings read live take effect
//! at once instead of at the next start.
//!
//! With no `VICTORY_LIVE_FILE` and no menu change, every reader costs one atomic load.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, RwLock};
use std::time::{Duration, Instant};

/// What the live file says of a setting: `None`, nothing (the start value holds);
/// `Some(None)`, unset; `Some(Some(v))`, the value `v`.
pub type Taken = Option<Option<String>>;

/// Bumped on every change of the live settings; 0 while there has been none.
static GENERATION: AtomicU64 = AtomicU64::new(0);

#[derive(Default)]
struct Settings {
    /// From the live file.
    file: BTreeMap<String, Option<String>>,
    /// From the F1 menu: below the file's.
    menu: BTreeMap<String, Option<String>>,
}

impl Settings {
    fn get(&self, name: &str) -> Taken {
        self.file.get(name).or_else(|| self.menu.get(name)).cloned()
    }
}

static SETTINGS: RwLock<Option<Settings>> = RwLock::new(None);

/// The names some live reader has read, since the start.
static READERS: Mutex<BTreeSet<&'static str>> = Mutex::new(BTreeSet::new());

/// Whether live settings can come at all: a live file was given. (The menu's own changes
/// start the generation count without it.)
fn file() -> Option<&'static PathBuf> {
    static FILE: OnceLock<Option<PathBuf>> = OnceLock::new();
    FILE.get_or_init(|| std::env::var_os("VICTORY_LIVE_FILE").filter(|v| !v.is_empty()).map(PathBuf::from)).as_ref()
}

/// Whether live readers note their names (only when a live file or the menu can change
/// something, so that a plain run does nothing more than before).
fn noting() -> bool {
    static ON: AtomicBool = AtomicBool::new(false);
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| ON.store(file().is_some(), Relaxed));
    ON.load(Relaxed) || GENERATION.load(Relaxed) != 0
}

/// The current generation: 0 while no live setting was ever given.
pub fn generation() -> u64 {
    GENERATION.load(Relaxed)
}

/// What the live settings say of `name` now.
pub fn lookup(name: &str) -> Taken {
    if GENERATION.load(Relaxed) == 0 {
        return None;
    }
    SETTINGS.read().unwrap_or_else(|e| e.into_inner()).as_ref()?.get(name)
}

/// Whether a live reader of `name` has run in this process.
pub fn read_live(name: &str) -> bool {
    READERS.lock().unwrap_or_else(|e| e.into_inner()).contains(name)
}

/// One place in the code that reads a setting live: what it found in the generation it
/// last looked at, so that a reader whose name the live settings leave out costs one
/// atomic load and a compare per call.
pub struct Site {
    /// The generation looked at, plus one (0: never).
    seen: AtomicU64,
    /// Whether the settings named it in that generation.
    named: AtomicBool,
    noted: AtomicBool,
}

impl Site {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Site {
        Site { seen: AtomicU64::new(0), named: AtomicBool::new(false), noted: AtomicBool::new(false) }
    }

    /// What the live settings say of `name` now ([`Taken`]).
    #[inline]
    pub fn taken(&self, name: &'static str) -> Taken {
        if !self.noted.load(Relaxed) && noting() {
            self.noted.store(true, Relaxed);
            READERS.lock().unwrap_or_else(|e| e.into_inner()).insert(name);
        }
        let generation = GENERATION.load(Relaxed);
        if generation == 0 {
            return None;
        }
        if self.seen.load(Relaxed) == generation + 1 && !self.named.load(Relaxed) {
            return None;
        }
        let taken = lookup(name);
        self.named.store(taken.is_some(), Relaxed);
        self.seen.store(generation + 1, Relaxed);
        taken
    }
}

/// For `live_once!`: `std::env::var(name)`, or what the live settings say of it.
pub fn var(taken: &Taken, name: &str) -> Result<String, std::env::VarError> {
    match taken {
        Some(Some(v)) => Ok(v.clone()),
        Some(None) => Err(std::env::VarError::NotPresent),
        None => std::env::var(name),
    }
}

/// For `live_once!`: `std::env::var_os(name)`, or what the live settings say of it.
pub fn var_os(taken: &Taken, name: &str) -> Option<std::ffi::OsString> {
    match taken {
        Some(v) => v.clone().map(Into::into),
        None => std::env::var_os(name),
    }
}

/// A setting read once into the `OnceLock` `$once` by `$body`, which reads its variable
/// through `$crate::live::var(&$taken, NAME)` or `var_os`: while the live settings name it,
/// `$body` is run again on their value at each call instead.
#[macro_export]
#[doc(hidden)]
macro_rules! live_once {
    ($name:literal, $once:ident, |$taken:ident| $body:expr) => {{
        static LIVE: $crate::live::Site = $crate::live::Site::new();
        let $taken: $crate::live::Taken = LIVE.taken($name);
        if $taken.is_some() {
            #[allow(clippy::redundant_closure_call)]
            (|| $body)()
        } else {
            *$once.get_or_init(|| $body)
        }
    }};
}

/// The menu changed `name` to `value` (empty: unset): put it under the live file's settings.
pub fn menu_set(name: &str, value: &str) {
    let value = (!value.is_empty()).then(|| value.to_owned());
    let shadowed = {
        let mut guard = SETTINGS.write().unwrap_or_else(|e| e.into_inner());
        let settings = guard.get_or_insert_with(Settings::default);
        if settings.menu.get(name) == Some(&value) {
            return;
        }
        settings.menu.insert(name.to_owned(), value.clone());
        GENERATION.fetch_add(1, Relaxed);
        settings.file.contains_key(name)
    };
    changed(&[(name.to_owned(), Some(value))], shadowed);
}

/// The lines of a live file, as settings (later lines win).
fn parse(text: &str) -> BTreeMap<String, Option<String>> {
    let mut out = BTreeMap::new();
    for line in text.lines() {
        let line = line.split(" #").next().unwrap_or("").trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(name) = line.strip_prefix('-') {
            let name = name.trim();
            if is_name(name) {
                out.insert(name.to_owned(), None);
            }
            continue;
        }
        let Some((name, value)) = line.split_once('=') else {
            continue;
        };
        let name = name.trim();
        if is_name(name) {
            out.insert(name.to_owned(), Some(value.trim().to_owned()));
        }
    }
    out
}

fn is_name(name: &str) -> bool {
    name.starts_with("VICTORY_") && name.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// What changed from `was` to `now`: each name with its new setting, `None` for taken out.
fn differences(was: &BTreeMap<String, Option<String>>, now: &BTreeMap<String, Option<String>>) -> Vec<(String, Option<Option<String>>)> {
    let mut out: Vec<_> = now
        .iter()
        .filter(|(k, v)| was.get(*k) != Some(*v))
        .map(|(k, v)| (k.clone(), Some(v.clone())))
        .collect();
    out.extend(was.keys().filter(|k| !now.contains_key(*k)).map(|k| (k.clone(), None)));
    out
}

/// The switches `VICTORY_AB` flips mid-run, where it is used (proven safe to change live).
const PROVEN: &[&str] = &[
    "VICTORY_ASYNC_SUBMIT",
    "VICTORY_COPY_BESIDE",
    "VICTORY_COVERED_REFRESH",
    "VICTORY_GROUP_WAITS",
    "VICTORY_GUARD_HOT",
    "VICTORY_IDLE_WALK_PAGED",
    "VICTORY_JOIN_PARTS",
    "VICTORY_KEEP_SHOWN",
    "VICTORY_MAP_THREADS",
    "VICTORY_PLACED_ORDER",
    "VICTORY_POOL_SMALL",
    "VICTORY_PRELUDE_BESIDE",
    "VICTORY_SHOW_NEW_LATER",
    "VICTORY_SPANS_QUICK",
    "VICTORY_SWEEP_FREE_ASIDE",
    "VICTORY_SYNC_FINE",
    "VICTORY_SYNC_IN_PLACE",
    "VICTORY_TITLE_SPANS",
    "VICTORY_UPLOAD_AHEAD",
];

/// Logs a change: the stretch of frames before it, then each setting and whether anything
/// reads it live.
fn changed(changes: &[(String, Option<Option<String>>)], shadowed: bool) {
    stretch_ends();
    for (name, setting) in changes {
        let what = match setting {
            None => "back to its start value".to_owned(),
            Some(None) => "unset".to_owned(),
            Some(Some(v)) => format!("= {v}"),
        };
        if shadowed {
            tracing::info!("live: {name} {what} (from the menu; the live file's line for it wins)");
        } else if !read_live(name) {
            tracing::warn!(
                "live: {name} {what}: nothing has read it live yet (read only at start, read by the translator, or not reached yet)"
            );
        } else if PROVEN.contains(&name.as_str()) {
            tracing::info!("live: {name} {what}");
        } else {
            tracing::info!("live: {name} {what} (not proven safe to change mid-run; a crash means it is not)");
        }
    }
}

/// Reads the live file again if it changed.
fn read_file(path: &std::path::Path, last: &mut Option<(std::time::SystemTime, u64)>) {
    let Ok(meta) = std::fs::metadata(path) else {
        return;
    };
    let stamp = (meta.modified().unwrap_or(std::time::UNIX_EPOCH), meta.len());
    if *last == Some(stamp) {
        return;
    }
    *last = Some(stamp);
    let Ok(text) = std::fs::read_to_string(path) else {
        return;
    };
    let now = parse(&text);
    let changes = {
        let mut guard = SETTINGS.write().unwrap_or_else(|e| e.into_inner());
        let settings = guard.get_or_insert_with(Settings::default);
        let changes = differences(&settings.file, &now);
        if changes.is_empty() {
            return;
        }
        settings.file = now;
        GENERATION.fetch_add(1, Relaxed);
        changes
    };
    changed(&changes, false);
}

/// Starts the thread that reads the live file and the shader override folder, once.
fn start() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let file = file().cloned();
        let shaders = shader_folder().cloned();
        if file.is_none() && shaders.is_none() {
            return;
        }
        if let Some(path) = &file {
            tracing::info!(path = %path.display(), "live: settings file read while the title runs");
        }
        if let Some(path) = &shaders {
            tracing::info!(path = %path.display(), "live: shader overrides read while the title runs");
        }
        let _ = std::thread::Builder::new().name("victory-live".into()).spawn(move || {
            let mut last = None;
            let mut overrides = ShaderScan::default();
            loop {
                if let Some(path) = &file {
                    read_file(path, &mut last);
                }
                if let Some(dir) = &shaders {
                    overrides.scan(dir);
                    #[cfg(windows)]
                    crate::pipeline::live::make_late();
                }
                std::thread::sleep(Duration::from_millis(100));
            }
        });
    });
}

/// `VICTORY_SHADER_OVERRIDE=<folder>`: translated shaders put in place of the run's own
/// while it runs (`crate::pipeline::live`).
fn shader_folder() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("VICTORY_SHADER_OVERRIDE").filter(|v| !v.is_empty()).map(PathBuf::from)).as_ref()
}

/// The override files seen, by name, with their stamp.
#[derive(Default)]
struct ShaderScan {
    seen: BTreeMap<String, (std::time::SystemTime, u64)>,
}

impl ShaderScan {
    fn scan(&mut self, dir: &std::path::Path) {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        let mut now = BTreeMap::new();
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Ok(meta) = entry.metadata() else { continue };
            if meta.is_file() && override_name(&name) {
                now.insert(name, (meta.modified().unwrap_or(std::time::UNIX_EPOCH), meta.len()));
            }
        }
        for (name, stamp) in &now {
            if self.seen.get(name) != Some(stamp) {
                put_override(dir, name, true);
            }
        }
        for name in self.seen.keys().filter(|n| !now.contains_key(*n)) {
            put_override(dir, name, false);
        }
        self.seen = now;
    }
}

fn override_name(name: &str) -> bool {
    #[cfg(windows)]
    return crate::pipeline::live::is_override(name);
    #[cfg(not(windows))]
    {
        let _ = name;
        false
    }
}

fn put_override(dir: &std::path::Path, name: &str, there: bool) {
    #[cfg(windows)]
    crate::pipeline::live::changed(dir, name, there);
    #[cfg(not(windows))]
    let _ = (dir, name, there);
}

/// The frames since the last change and in the last second.
struct Frames {
    stretch: u64,
    since: Instant,
    last: Option<Instant>,
    times: Vec<f32>,
    second: Vec<f32>,
    second_began: Instant,
    draws: u64,
    second_draws: u64,
    drawn: u64,
}

static FRAMES: Mutex<Option<Frames>> = Mutex::new(None);

/// The frames' mean, median and nine tenths.
fn summary(frames: &[f32]) -> (f32, f32, f32) {
    if frames.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut frames = frames.to_vec();
    let mean = frames.iter().sum::<f32>() / frames.len() as f32;
    frames.sort_by(f32::total_cmp);
    (mean, frames[frames.len() / 2], frames[frames.len() * 9 / 10])
}

/// The settings in force, in short, for the log and the stats.
fn in_force() -> String {
    let settings = SETTINGS.read().unwrap_or_else(|e| e.into_inner());
    let Some(s) = settings.as_ref() else {
        return String::new();
    };
    let mut all = s.menu.clone();
    all.extend(s.file.clone());
    all.iter()
        .map(|(k, v)| match v {
            Some(v) => format!("{k}={v}"),
            None => format!("-{k}"),
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Logs the stretch of frames that a change ends, and begins the next.
fn stretch_ends() {
    let mut frames = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    let Some(f) = frames.as_mut() else {
        return;
    };
    let (mean, median, most) = summary(&f.times);
    if !f.times.is_empty() {
        tracing::info!(
            "live: stretch {} ({:.1} s): {} frames, mean {mean:.2} ms, median {median:.2}, p90 {most:.2}, {:.0} draws a frame",
            f.stretch,
            f.since.elapsed().as_secs_f32(),
            f.times.len(),
            f.draws as f64 / f.times.len().max(1) as f64
        );
    }
    f.stretch += 1;
    f.since = Instant::now();
    f.times.clear();
    f.draws = 0;
}

/// The title presented a frame (every build): starts the live thread on the first, and
/// counts frame times for the stretch and the stats.
pub fn presented(drawn: u64) {
    start();
    if file().is_none() && GENERATION.load(Relaxed) == 0 {
        return;
    }
    let now = Instant::now();
    let mut frames = FRAMES.lock().unwrap_or_else(|e| e.into_inner());
    let f = frames.get_or_insert_with(|| Frames {
        stretch: 0,
        since: now,
        last: None,
        times: Vec::new(),
        second: Vec::new(),
        second_began: now,
        draws: 0,
        second_draws: 0,
        drawn,
    });
    let draws = drawn.saturating_sub(f.drawn);
    f.drawn = drawn;
    if let Some(last) = f.last {
        // The first 250 ms after a change are left out: pipelines made again, caches.
        let ms = (now - last).as_secs_f32() * 1000.0;
        if (now - f.since) > Duration::from_millis(250) {
            f.times.push(ms);
            f.draws += draws;
        }
        f.second.push(ms);
        f.second_draws += draws;
    }
    f.last = Some(now);
    if now - f.second_began >= Duration::from_secs(1) {
        let (mean, median, most) = summary(&f.second);
        let (s_mean, s_median, s_most) = summary(&f.times);
        let line = format!(
            "{{\"generation\":{},\"stretch\":{},\"stretch_seconds\":{:.2},\"second\":{{\"frames\":{},\"mean\":{mean:.3},\"median\":{median:.3},\"p90\":{most:.3},\"draws\":{:.0}}},\"stretch_frames\":{{\"frames\":{},\"mean\":{s_mean:.3},\"median\":{s_median:.3},\"p90\":{s_most:.3},\"draws\":{:.0}}},\"settings\":{}}}\n",
            GENERATION.load(Relaxed),
            f.stretch,
            (now - f.since).as_secs_f32(),
            f.second.len(),
            f.second_draws as f64 / f.second.len().max(1) as f64,
            f.times.len(),
            f.draws as f64 / f.times.len().max(1) as f64,
            json_string(&in_force()),
        );
        f.second.clear();
        f.second_draws = 0;
        f.second_began = now;
        drop(frames);
        if let Some(path) = file() {
            let mut stats = path.clone().into_os_string();
            stats.push(".stats");
            let stats = PathBuf::from(stats);
            let tmp = stats.with_extension("stats.tmp");
            if std::fs::write(&tmp, line).is_ok() {
                let _ = std::fs::rename(&tmp, &stats);
            }
        }
    }
}

fn json_string(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_are_read_as_settings() {
        let s = parse("# c\n\nVICTORY_A=1\n -VICTORY_B \nVICTORY_C = 0.5 # why\nnot a line\nPATH=x\nVICTORY_A=2\n");
        assert_eq!(s.get("VICTORY_A"), Some(&Some("2".to_owned())));
        assert_eq!(s.get("VICTORY_B"), Some(&None));
        assert_eq!(s.get("VICTORY_C"), Some(&Some("0.5".to_owned())));
        assert_eq!(s.len(), 3);
    }

    #[test]
    fn changes_are_found() {
        let was = parse("VICTORY_A=1\nVICTORY_B=1\n");
        let now = parse("VICTORY_A=1\nVICTORY_B=0\n-VICTORY_C\n");
        let d = differences(&was, &now);
        assert_eq!(d, vec![("VICTORY_B".to_owned(), Some(Some("0".to_owned()))), ("VICTORY_C".to_owned(), Some(None))]);
        let d = differences(&now, &parse(""));
        assert_eq!(d.len(), 3);
        assert!(d.iter().all(|(_, s)| s.is_none()));
    }

    #[test]
    fn live_values_stand_for_the_environment() {
        assert_eq!(var(&Some(Some("3".into())), "VICTORY_NONE_SUCH"), Ok("3".to_owned()));
        assert!(var(&Some(None), "PATH").is_err());
        assert_eq!(var_os(&Some(None), "PATH"), None);
        assert_eq!(var_os(&None, "VICTORY_NONE_SUCH"), None);
    }

    #[test]
    fn the_file_is_read_again_when_it_changes() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("live.txt");
        let mut last = None;
        std::fs::write(&path, "VICTORY_LIVE_TEST_FILE=7\n").unwrap();
        read_file(&path, &mut last);
        assert_eq!(lookup("VICTORY_LIVE_TEST_FILE"), Some(Some("7".to_owned())));
        let stamp = last;
        read_file(&path, &mut last);
        assert_eq!(last, stamp, "an unchanged file is not read again");
        std::fs::write(&path, "# none\n").unwrap();
        read_file(&path, &mut last);
        assert_eq!(lookup("VICTORY_LIVE_TEST_FILE"), None);
    }

    #[test]
    fn a_site_follows_the_settings() {
        static ONCE: OnceLock<bool> = OnceLock::new();
        let read = || crate::live_once!("VICTORY_LIVE_TEST_SITE", ONCE, |taken| var_os(&taken, "VICTORY_LIVE_TEST_SITE").is_some_and(|v| v == "1"));
        assert!(!read());
        menu_set("VICTORY_LIVE_TEST_SITE", "1");
        assert!(read());
        assert!(read_live("VICTORY_LIVE_TEST_SITE"));
        menu_set("VICTORY_LIVE_TEST_SITE", "");
        assert!(!read());
        assert_eq!(summary(&[30.0, 10.0, 20.0]), (20.0, 20.0, 30.0));
        assert_eq!(json_string("a\"b\\"), "\"a\\\"b\\\\\"");
    }
}
