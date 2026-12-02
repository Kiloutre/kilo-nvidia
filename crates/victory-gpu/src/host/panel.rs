//! Slim vertical Top-Left F3 stats panel (frame times over a rolling 10 s
//! window, this process's memory, the copy split; 2-minute sparkline graphs),
//! startup notice banner, and F2 performance advisor, rendered with smooth
//! anti-aliased Consolas text, 1px drop shadow, and a Vice City color theme.

use std::sync::{Once, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_F2, VK_F3, VK_F7, VK_F8};
use windows_sys::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowThreadProcessId};

use super::font::{Canvas, Rgb, bpp, theme};
use super::{Host, HostList, transition};

const EVERY: Duration = Duration::from_millis(500);
const UPLOADS: usize = 4;
const GRAPHS: usize = 4;
const HISTORY: usize = 190;

fn asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PANEL"))
}

pub(super) fn shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(asked()))
}

fn pressed() -> bool {
    static DOWN: AtomicBool = AtomicBool::new(false);
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F3)) } < 0;
    if DOWN.swap(down, Ordering::Relaxed) || !down {
        return false;
    }
    let mut process = 0;
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

fn watch_f3() {
    static WATCH: Once = Once::new();
    WATCH.call_once(|| {
        let _ = std::thread::Builder::new().name("panel keys".into()).spawn(|| loop {
            std::thread::sleep(Duration::from_millis(10));
            if pressed() {
                shown().fetch_xor(true, Ordering::Relaxed);
            }
        });
    });
}

fn flush_pressed() -> Option<u8> {
    static DOWN: [AtomicBool; 2] = [const { AtomicBool::new(false) }; 2];
    let mut asked = None;
    let keys = [
        (VK_F8, crate::resource::FLUSH_SOFT),
        (VK_F7, crate::resource::FLUSH_HARD),
    ];
    for (was, (key, kind)) in DOWN.iter().zip(keys) {
        let down = unsafe { GetAsyncKeyState(i32::from(key)) } < 0;
        if !was.swap(down, Ordering::Relaxed) && down {
            asked = Some(kind);
        }
    }
    let kind = asked?;
    let mut process = 0;
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    (process == std::process::id()).then_some(kind)
}

fn scale_pct(height: u32) -> u32 {
    std::env::var("VICTORY_UI_PCT").ok().and_then(|v| v.parse::<u32>().ok()).filter(|&s| s >= 50).unwrap_or_else(|| ((height * 117) / 1080).clamp(95, 275))
}

#[inline]
fn s(base: u32, pct: u32) -> u32 {
    ((base * pct) + 50) / 100
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Stats,
    Notice(u32, u32),
    Advisor,
}

fn box_size(kind: Kind, pct: u32) -> (u32, u32) {
    match kind {
        // Tall enough for every row and the graphs at any scale; what is
        // drawn is cut at the last graph (`Buffers::draw_h`).
        Kind::Stats => (s(240, pct).max(180), s(680, pct).max(520)),
        Kind::Notice(cols, lines) => {
            let w = s((cols.max(20) * 9 + 28).min(560), pct).max(220);
            let h = s(lines.max(1) * 20 + 20, pct).max(40);
            (w, h)
        }
        Kind::Advisor => (s(610, pct).max(420), s(172, pct).max(124)),
    }
}

#[derive(Clone)]
enum StatRow {
    Metric { label: &'static str, value: String, color: Rgb, bold: bool, small: bool },
    Divider,
    /// A divider with a small title under it.
    Heading(String),
}

/// Running totals the panel and the advisor read twice a second; their
/// differences, per frame, are what they show. The counters the
/// frame-rate line empties every second are read with what it took out of
/// them (`super::running_total`), so no reset falls between two samples.
#[derive(Clone, Copy, Default)]
struct Counters([u64; COUNTERS]);

/// Indices into [`Counters`].
mod at {
    /// Microseconds the submitting thread worked (preparing, copying back).
    pub(super) const SUBMIT_US: usize = 0;
    /// Microseconds the card had nothing of ours queued.
    pub(super) const IDLE_US: usize = 1;
    /// Microseconds the submitting thread stood waiting for the card.
    pub(super) const WAITS_US: usize = 2;
    /// Title memory copies: microseconds, bytes.
    pub(super) const COPY_US: usize = 3;
    pub(super) const COPY_BYTES: usize = 4;
    /// Texture refreshes: microseconds, bytes read.
    pub(super) const TEX_US: usize = 5;
    pub(super) const TEX_BYTES: usize = 6;
    /// Copy back into title memory: microseconds, bytes that differed.
    pub(super) const BACK_US: usize = 7;
    pub(super) const BACK_BYTES: usize = 8;
    /// Bytes copied to card sides.
    pub(super) const CARD_BYTES: usize = 9;
    /// Draws dropped (no host pipeline), draws made.
    pub(super) const DROPPED: usize = 10;
    pub(super) const DRAWN: usize = 11;
}

const COUNTERS: usize = 12;

impl Counters {
    fn now() -> Counters {
        use super::{CARD_CLOCK_US, COPY_BACK, PREPARING, TAKEN_CARD_CLOCK_US, TAKEN_COPY_BACK, TAKEN_PREPARING, running_total};
        let get = |a: &std::sync::atomic::AtomicU64| a.load(Ordering::Relaxed);
        Counters([
            super::worked(),
            running_total(&CARD_CLOCK_US[0], &TAKEN_CARD_CLOCK_US[0]),
            running_total(&CARD_CLOCK_US[2], &TAKEN_CARD_CLOCK_US[2]),
            running_total(&PREPARING[0], &TAKEN_PREPARING[0]),
            running_total(&PREPARING[1], &TAKEN_PREPARING[1]),
            running_total(&PREPARING[2], &TAKEN_PREPARING[2]),
            running_total(&PREPARING[3], &TAKEN_PREPARING[3]),
            running_total(&COPY_BACK[0], &TAKEN_COPY_BACK[0]),
            running_total(&COPY_BACK[1], &TAKEN_COPY_BACK[1]),
            get(&crate::shadow::CARD_STATS[0]),
            crate::draw::dropped_all(),
            crate::draw::drawn(),
        ])
    }

    /// Per frame since `before`, which becomes the newer of the two for
    /// each counter: a running total may dip for a moment (a count taken
    /// back, a reset not yet added to its total), and is then counted from
    /// where it was, not twice.
    fn since(self, before: &mut Counters, frames: f64) -> [f64; COUNTERS] {
        let mut out = [0.0; COUNTERS];
        for (i, out) in out.iter_mut().enumerate() {
            let (was, is) = (before.0[i], self.0[i]);
            *out = is.saturating_sub(was) as f64 / frames.max(1.0);
            before.0[i] = was.max(is);
        }
        out
    }
}

/// The rolling window of the frame-time rows.
const WINDOW_MS: f64 = 10_000.0;
/// Frame times kept for it: 10 s at up to 819 frames a second (32 KiB).
const TIMES: usize = 8192;

/// The times of the last frames (ms), in a ring made at the first frame
/// the panel is shown; with room to sort a window of them, so a refresh
/// allocates nothing.
struct Times {
    ring: Vec<f32>,
    scratch: Vec<f32>,
    next: usize,
    len: usize,
    room: usize,
}

impl Times {
    fn new(room: usize) -> Times {
        Times { ring: Vec::new(), scratch: Vec::new(), next: 0, len: 0, room: room.max(1) }
    }

    fn clear(&mut self) {
        (self.next, self.len) = (0, 0);
    }

    fn push(&mut self, ms: f32) {
        if self.ring.is_empty() {
            self.ring = vec![0.0; self.room];
            self.scratch = Vec::with_capacity(self.room);
        }
        self.ring[self.next] = ms;
        self.next = (self.next + 1) % self.room;
        self.len = (self.len + 1).min(self.room);
    }

    /// The newest frames that together last `window_ms` (or all kept, if
    /// fewer), and their statistics.
    fn stats(&mut self, window_ms: f64) -> Option<FrameStats> {
        self.scratch.clear();
        let mut sum = 0.0;
        for back in 1..=self.len {
            if sum >= window_ms {
                break;
            }
            let ms = self.ring[(self.next + self.room - back) % self.room];
            sum += f64::from(ms);
            self.scratch.push(ms);
        }
        frame_stats(&mut self.scratch)
    }
}

/// Statistics of a window of frame times, in ms.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct FrameStats {
    frames: usize,
    span_ms: f64,
    avg_ms: f64,
    median_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    longest_ms: f64,
}

/// Frames a second at `ms` a frame (0 for no time).
fn fps(ms: f64) -> f64 {
    if ms > 0.0 { 1e3 / ms } else { 0.0 }
}

/// The 0-based index of the nearest-rank `p`th percentile of `n` sorted
/// values (`n` > 0).
fn rank(n: usize, p: usize) -> usize {
    (n * p).div_ceil(100).max(1) - 1
}

/// The statistics of `times` (reordered; no allocation): the average is
/// the time over the frames, so its frame rate is frames over time; the
/// median of an even count is the mean of the middle two; p95 and p99 are
/// nearest-rank percentiles.
fn frame_stats(times: &mut [f32]) -> Option<FrameStats> {
    let n = times.len();
    if n == 0 {
        return None;
    }
    let span_ms: f64 = times.iter().map(|&t| f64::from(t)).sum();
    let longest = times.iter().fold(0.0f32, |a, &b| a.max(b));
    let order = |a: &f32, b: &f32| a.total_cmp(b);
    // Each select leaves the smaller values before its index, so the next
    // can look only there: p99, then p95, then the median.
    let (k99, k95, mid) = (rank(n, 99), rank(n, 95), n / 2);
    times.select_nth_unstable_by(k99, order);
    let p99 = times[k99];
    times[..=k99].select_nth_unstable_by(k95, order);
    let p95 = times[k95];
    times[..=k95].select_nth_unstable_by(mid, order);
    let upper = f64::from(times[mid]);
    let median = if n % 2 == 1 {
        upper
    } else {
        let lower = times[..mid].iter().fold(f32::MIN, |a, &b| a.max(b));
        (f64::from(lower) + upper) / 2.0
    };
    Some(FrameStats {
        frames: n,
        span_ms,
        avg_ms: span_ms / n as f64,
        median_ms: median,
        p95_ms: f64::from(p95),
        p99_ms: f64::from(p99),
        longest_ms: f64::from(longest),
    })
}

pub(super) fn process_memory() -> (u64, u64) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    (c.WorkingSetSize as u64, c.PagefileUsage as u64)
}

/// This process's memory (the game and this layer together).
#[derive(Clone, Copy, Default)]
struct Game {
    /// Private commit (Private Bytes).
    commit: u64,
    working_set: u64,
    /// `None`: Windows older than 10 21H2 (no `PROCESS_MEMORY_COUNTERS_EX2`).
    private_ws: Option<u64>,
    /// Page faults since the start, soft and hard together.
    faults: u32,
}

fn game_memory() -> Game {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX2};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a zeroed plain struct, filled by the call for our own process.
    let mut c: PROCESS_MEMORY_COUNTERS_EX2 = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX2>() as u32;
    // SAFETY: as above.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) } != 0 {
        return Game {
            commit: c.PrivateUsage as u64,
            working_set: c.WorkingSetSize as u64,
            private_ws: Some(c.PrivateWorkingSetSize as u64),
            faults: c.PageFaultCount,
        };
    }
    let (working_set, commit) = process_memory();
    Game { commit, working_set, private_ws: None, faults: 0 }
}

fn pc_memory() -> (u64, u64, u64) {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
    unsafe { GlobalMemoryStatusEx(&mut m) };
    (m.ullAvailPhys, m.ullTotalPhys, m.ullAvailPageFile)
}

fn cpu_times() -> (u64, u64, u64) {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};
    let t = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32) | u64::from(f.dwLowDateTime);
    let z = || FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut created, mut exited, mut kernel, mut user) = (z(), z(), z(), z());
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user) };
    let (mut idle, mut sys_kernel, mut sys_user) = (z(), z(), z());
    unsafe { GetSystemTimes(&mut idle, &mut sys_kernel, &mut sys_user) };
    (t(kernel) + t(user), t(idle), t(sys_kernel) + t(sys_user))
}

fn cpu_percent(before: (u64, u64, u64), now: (u64, u64, u64), seconds: f64, cores: f64) -> (f64, f64) {
    let ours = now.0.saturating_sub(before.0) as f64 / 1e7;
    let game = 100.0 * ours / (seconds * cores).max(1e-9);
    let (idle, all) = (now.1.saturating_sub(before.1) as f64, now.2.saturating_sub(before.2) as f64);
    let pc = if all > 0.0 { 100.0 * (all - idle) / all } else { 0.0 };
    (game.clamp(0.0, 100.0), pc.clamp(0.0, 100.0))
}

/// What a refresh reads from Windows and the card, once.
#[derive(Clone, Copy, Default)]
struct Pc {
    cpu_game: f64,
    cpu_pc: f64,
    free: u64,
    total: u64,
    commit_left: u64,
    game: Game,
    faults_per_s: f64,
    /// [`Host::video_memory`]: budget, used, shared budget, shared used.
    vram: [u64; 4],
    pressure: bool,
    /// `VICTORY_COPY_BESIDE`, `VICTORY_STORE_BESIDE` (live switches).
    beside: (bool, bool),
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

/// A rate, short: 950, 12K, 1.5M.
fn per_second(n: f64) -> String {
    if n >= 1e6 {
        format!("{:.1}M", n / 1e6)
    } else if n >= 1e4 {
        format!("{:.0}K", n / 1e3)
    } else {
        format!("{n:.0}")
    }
}

/// Time and bytes per frame: "1.2 ms 34.5 MB".
fn ms_mb(us: f64, bytes: f64) -> String {
    format!("{:.1} ms {:.1} MB", us / 1e3, bytes / 1e6)
}

/// Two values: "59.8 / 16.7".
fn pair(a: f64, b: f64) -> String {
    format!("{a:.1} / {b:.1}")
}

fn metric(label: &'static str, value: String, color: Rgb) -> StatRow {
    StatRow::Metric { label, value, color, bold: false, small: false }
}

fn small(label: &'static str, value: String) -> StatRow {
    StatRow::Metric { label, value, color: theme::MUTED, bold: false, small: true }
}

/// The frame rows of the rolling window.
fn window_rows(window: Option<FrameStats>) -> Vec<StatRow> {
    let Some(w) = window else {
        return vec![StatRow::Heading("FRAMES, ROLLING WINDOW".to_owned()), metric("AVG FPS / MS", "-".to_owned(), theme::TEXT)];
    };
    let low = fps(w.p99_ms);
    let avg_fps = fps(w.avg_ms);
    // The 1 % low under half the average: hitches, not a slow scene.
    let low_col = if low < avg_fps * 0.5 { theme::AMBER } else { theme::TEXT };
    let long_col = if w.longest_ms > w.median_ms * 4.0 && w.longest_ms > 50.0 { theme::AMBER } else { theme::MUTED };
    vec![
        StatRow::Heading(format!("FRAMES, LAST {:.0} S", (w.span_ms / 1e3).min(WINDOW_MS / 1e3))),
        metric("AVG FPS / MS", pair(avg_fps, w.avg_ms), theme::TEXT),
        metric("MEDIAN FPS / MS", pair(fps(w.median_ms), w.median_ms), theme::TEXT),
        metric("P95 / P99 MS", pair(w.p95_ms, w.p99_ms), theme::TEXT),
        metric("1% LOW FPS", format!("{low:.1}"), low_col),
        metric("LONGEST", format!("{:.0} ms", w.longest_ms), long_col),
    ]
}

fn build_rows(c: &[f64; COUNTERS], ms: f64, window: Option<FrameStats>, cost: f64, pc: &Pc, output: (u32, u32)) -> Vec<StatRow> {
    let [budget, used, _, shared] = pc.vram;
    let idle = (c[at::IDLE_US] / 1e3).min(ms);
    let fps = fps(ms);
    let (fg_lbl, fg_val, fg_col) = match crate::streamline::framegen_reading() {
        crate::streamline::FramegenReading::Off => ("FG", "OFF".to_owned(), theme::MUTED),
        crate::streamline::FramegenReading::Dlss(None) => ("FG", "WAIT".to_owned(), theme::AMBER),
        crate::streamline::FramegenReading::Dlss(Some(per)) => {
            let lbl = match per {
                2 => "FG 2X",
                3 => "FG 3X",
                4 => "FG 4X",
                5 => "FG 5X",
                6 => "FG 6X",
                _ => "FG",
            };
            (lbl, format!("{:.1} FPS", fps * f64::from(per)), theme::MINT)
        }
        crate::streamline::FramegenReading::Fsr => ("FSR3", "2X ON".to_owned(), theme::MINT),
    };
    let dlss_val = match crate::streamline::upscaled_lately() {
        Some((mode, _, _, Some(preset))) => format!("{} ({preset})", mode.to_ascii_uppercase()),
        Some((mode, _, _, None)) => mode.to_ascii_uppercase(),
        None => format!("OFF {}P", output.1),
    };
    let (rt_val, rt_col, rt_bold) = if crate::hwrt::active() {
        ("DXR".to_owned(), theme::PINK, true)
    } else if std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
        ("ON".to_owned(), theme::PINK, true)
    } else {
        ("OFF".to_owned(), theme::MUTED, false)
    };
    let vram_col = if budget > 0 && (used as f64 / budget as f64) > 0.85 { theme::CORAL } else { theme::TEXT };
    let drop_col = if c[at::DROPPED] >= 1.0 { theme::CORAL } else { theme::MINT };
    let free_col = if pc.free < (3u64 << 30) { theme::AMBER } else { theme::TEXT };
    let (pressure, pressure_col) = if pc.pressure { ("ON", theme::AMBER) } else { ("OFF", theme::MUTED) };
    let on_off = |on: bool| if on { "ON" } else { "OFF" };
    let beside_col = if pc.beside.0 || pc.beside.1 { theme::MINT } else { theme::MUTED };
    let private_ws = pc.game.private_ws.map_or_else(|| "N/A".to_owned(), |b| format!("{:.2} GB", gb(b)));

    let mut rows = vec![
        StatRow::Metric { label: "FPS (0.5 S)", value: format!("{fps:.1}"), color: theme::CYAN, bold: true, small: false },
        metric("FRAME (0.5 S)", format!("{ms:.1} ms"), theme::TEXT),
    ];
    rows.extend(window_rows(window));
    rows.extend([
        StatRow::Divider,
        StatRow::Metric { label: fg_lbl, value: fg_val, color: fg_col, bold: true, small: false },
        metric("DLSS", dlss_val, theme::CYAN),
        StatRow::Metric { label: "RT", value: rt_val, color: rt_col, bold: rt_bold, small: false },
        StatRow::Heading("PER FRAME, LAST 0.5 S".to_owned()),
        metric("DRAWS", format!("{:.0}", c[at::DRAWN]), theme::TEXT),
        metric("DROPPED", format!("{:.0}", c[at::DROPPED]), drop_col),
        metric("SUBMIT BUSY", format!("{:.1} ms", c[at::SUBMIT_US] / 1e3), theme::TEXT),
        metric("WAITS FOR GPU", format!("{:.1} ms", c[at::WAITS_US] / 1e3), theme::TEXT),
        metric("GPU BUSY", format!("{:.1} ms", ms - idle), theme::TEXT),
        metric("TITLE COPIES", ms_mb(c[at::COPY_US], c[at::COPY_BYTES]), theme::TEXT),
        metric("TEX REFRESH", ms_mb(c[at::TEX_US], c[at::TEX_BYTES]), theme::TEXT),
        metric("CARD COPIES", format!("{:.1} MB", c[at::CARD_BYTES] / 1e6), theme::TEXT),
        metric("COPY BACK", ms_mb(c[at::BACK_US], c[at::BACK_BYTES]), theme::MUTED),
        metric("COPY / STORE BESIDE", format!("{} / {}", on_off(pc.beside.0), on_off(pc.beside.1)), beside_col),
        StatRow::Heading("THIS PROCESS (GAME + LAYER)".to_owned()),
        metric("GAME COMMIT", format!("{:.2} GB", gb(pc.game.commit)), theme::TEXT),
        metric("GAME WS", format!("{:.2} GB", gb(pc.game.working_set)), theme::TEXT),
        metric("GAME PRIV WS", private_ws, theme::TEXT),
        small("FAULTS/S SOFT+HARD", per_second(pc.faults_per_s)),
        metric("GAME VRAM", format!("{:.1}/{:.1}G", gb(used), gb(budget)), vram_col),
        metric("GAME SHARED GPU", format!("{:.1} GB", gb(shared)), theme::MUTED),
        StatRow::Heading("WHOLE PC".to_owned()),
        metric("PC FREE RAM", format!("{:.1}/{:.0}G", gb(pc.free), gb(pc.total)), free_col),
        metric("PC COMMIT LEFT", format!("{:.1} GB", gb(pc.commit_left)), theme::MUTED),
        metric("CPU GAME / PC", format!("{:.0}% / {:.0}%", pc.cpu_game, pc.cpu_pc), theme::TEXT),
        metric("PRESSURE MODE", pressure.to_owned(), pressure_col),
        small("THIS PANEL", format!("{cost:.0} us")),
    ]);
    rows
}

/// The stats picture and the height drawn (the rest is not copied).
fn render_stats(rows: &[StatRow], history: &[Vec<f32>], pct: u32, format: DXGI_FORMAT, pitch: usize) -> Option<(Vec<u8>, u32)> {
    let (w, h) = box_size(Kind::Stats, pct);
    let mut c = Canvas::new(w, h)?;
    let border = (pct / 100).max(1);
    let bar_h = s(3, pct).max(2);
    let pad_x = s(10, pct) as i32;
    let right_x = w as i32 - pad_x;
    let shadow = (pct / 110).max(1) as i32;
    let f_main = s(12, pct) as i32;
    let f_small = s(10, pct) as i32;
    let row_step = s(15, pct) as i32;
    let small_step = s(13, pct) as i32;

    c.clear(theme::BG);

    let mut y = (bar_h + s(7, pct)) as i32;
    for r in rows {
        match r {
            StatRow::Metric { label, value, color, bold, small } => {
                let fh = if *small { f_small } else { f_main };
                let lcol = if *small { theme::MUTED } else { theme::LABEL };
                c.text(pad_x, y, label, "Consolas", fh, false, lcol, shadow);
                c.text_right(right_x, y, value, "Consolas", fh, *bold, *color, shadow);
                y += if *small { small_step } else { row_step };
            }
            StatRow::Divider => {
                let dy = (y + s(2, pct) as i32).max(0) as u32;
                c.fill_rect(pad_x as u32, dy, w.saturating_sub(pad_x as u32), dy + border, theme::DIVIDER);
                y += s(7, pct) as i32;
            }
            StatRow::Heading(title) => {
                let dy = (y + s(2, pct) as i32).max(0) as u32;
                c.fill_rect(pad_x as u32, dy, w.saturating_sub(pad_x as u32), dy + border, theme::DIVIDER);
                y += s(6, pct) as i32;
                c.text(pad_x, y, title, "Consolas", f_small, true, theme::PINK, shadow);
                y += small_step;
            }
        }
    }

    // 4 compact 2-minute sparkline graphs (FPS/60, CPU, RAM, VRAM)
    let dy = (y + s(2, pct) as i32).max(0) as u32;
    c.fill_rect(pad_x as u32, dy, w.saturating_sub(pad_x as u32), dy + border, theme::DIVIDER);
    let gx0 = pad_x as u32;
    let gx1 = w.saturating_sub(pad_x as u32);
    let gw = gx1.saturating_sub(gx0);
    let mut gy = dy + s(6, pct);
    let gh = s(14, pct).max(10);
    let ggap = s(4, pct).max(2);
    let g_cols = [theme::CYAN, theme::PINK, theme::AMBER, theme::MINT];
    let g_lbls = ["FPS", "CPU", "RAM", "VRAM"];
    let f_glbl = s(9, pct) as i32;

    for i in 0..GRAPHS {
        if gy + gh >= h.saturating_sub(border) {
            break;
        }
        c.fill_rect(gx0, gy, gx1, gy + gh, theme::GRAPH_BG);
        if let Some(samples) = history.get(i) {
            let n = samples.len();
            if n > 0 && gw > 0 {
                let cols = gw.min(HISTORY as u32);
                for dx in 0..cols {
                    let back = (cols - 1 - dx) as usize;
                    if let Some(&val) = n.checked_sub(1 + back).and_then(|k| samples.get(k)) {
                        let bh = (val.clamp(0.0, 1.0) * (gh - 1) as f32).round() as u32;
                        if bh > 0 {
                            let x = gx1 - cols + dx;
                            c.fill_rect(x, gy + gh - bh, x + 1, gy + gh, g_cols[i]);
                        }
                    }
                }
            }
        }
        c.text(gx0 as i32 + 2, gy as i32 + 1, g_lbls[i], "Consolas", f_glbl, true, theme::TEXT, 1);
        gy += gh + ggap;
    }

    // The border, around what is drawn.
    let draw_h = (gy + s(4, pct)).min(h);
    c.fill_rect(0, 0, w, border, theme::BORDER);
    c.fill_rect(0, draw_h.saturating_sub(border), w, draw_h, theme::BORDER);
    c.fill_rect(0, 0, border, draw_h, theme::BORDER);
    c.fill_rect(w.saturating_sub(border), 0, w, draw_h, theme::BORDER);
    c.top_gradient_bar(bar_h, theme::PINK, theme::CYAN);
    c.pack(format, pitch).map(|pic| (pic, draw_h))
}

fn render_notice(lines: &[String], kind: Kind, pct: u32, format: DXGI_FORMAT, pitch: usize) -> Option<Vec<u8>> {
    let (w, h) = box_size(kind, pct);
    let mut c = Canvas::new(w, h)?;
    let border = (pct / 100).max(1);
    let bar_h = s(3, pct).max(2);
    let pad_x = s(14, pct) as i32;
    let shadow = (pct / 110).max(1) as i32;
    let fh = s(13, pct) as i32;
    let step = s(18, pct) as i32;

    c.clear(theme::BG);
    c.stroke_border(border, theme::BORDER);
    c.top_gradient_bar(bar_h, theme::PINK, theme::CYAN);

    let mut y = (bar_h + s(9, pct)) as i32;
    for (idx, line) in lines.iter().enumerate() {
        let col = if idx == 0 { theme::CYAN } else { theme::TEXT };
        c.text(pad_x, y, line, "Consolas", fh, idx == 0, col, shadow);
        y += step;
    }
    c.pack(format, pitch)
}

fn render_advisor(lines: &[String], pct: u32, format: DXGI_FORMAT, pitch: usize) -> Option<(Vec<u8>, u32)> {
    let (w, max_h) = box_size(Kind::Advisor, pct);
    let mut c = Canvas::new(w, max_h)?;
    let border = (pct / 100).max(1);
    let bar_h = s(3, pct).max(2);
    let pad_x = s(14, pct) as i32;
    let shadow = (pct / 110).max(1) as i32;
    let fh = s(12, pct) as i32;
    let step = s(17, pct) as i32;
    let visible = lines.len().max(1) as u32;
    let draw_h = (bar_h + s(8, pct) + visible * s(17, pct) + s(6, pct)).min(max_h);

    c.clear(theme::BG);
    c.fill_rect(0, 0, w, border, theme::BORDER);
    c.fill_rect(0, draw_h.saturating_sub(border), w, draw_h, theme::BORDER);
    c.fill_rect(0, 0, border, draw_h, theme::BORDER);
    c.fill_rect(w.saturating_sub(border), 0, w, draw_h, theme::BORDER);
    c.top_gradient_bar(bar_h, theme::PINK, theme::CYAN);

    let mut y = (bar_h + s(8, pct)) as i32;
    for (idx, line) in lines.iter().enumerate() {
        let (col, bold) = if idx == 0 {
            (theme::CYAN, true)
        } else if line.starts_with("LIMIT:") || line.starts_with("ALSO:") {
            (theme::CORAL, true)
        } else if line.starts_with("  TRY:") {
            (theme::MINT, false)
        } else if line.starts_with("NOTE:") {
            (theme::AMBER, false)
        } else {
            (theme::MUTED, false)
        };
        c.text(pad_x, y, line, "Consolas", fh, bold, col, shadow);
        y += step;
    }
    c.pack(format, pitch).map(|pic| (pic, draw_h))
}

struct Buffers {
    format: DXGI_FORMAT,
    pct: u32,
    width: u32,
    height: u32,
    draw_h: u32,
    pitch: u32,
    uploads: Vec<(ID3D12Resource, *mut u8)>,
    card: ID3D12Resource,
    turn: usize,
    fresh: bool,
    used: bool,
}

unsafe impl Send for Buffers {}

impl Buffers {
    fn new(host: &Host, kind: Kind, format: DXGI_FORMAT, pct: u32) -> Option<Buffers> {
        let (width, height) = box_size(kind, pct);
        let pitch = (width * bpp(format)?).next_multiple_of(256);
        let bytes = u64::from(pitch) * u64::from(height);
        let uploads = (0..UPLOADS).map(|_| host.upload_buffer(bytes)).collect::<Option<Vec<_>>>()?;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut card: Option<ID3D12Resource> = None;
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut card)
                .ok()?;
        }
        Some(Buffers { format, pct, width, height, draw_h: height, pitch, uploads, card: card?, turn: 0, fresh: false, used: false })
    }

    fn upload(&mut self, picture: Vec<u8>) {
        self.turn = (self.turn + 1) % UPLOADS;
        unsafe { std::ptr::copy_nonoverlapping(picture.as_ptr(), self.uploads[self.turn].1, picture.len()) };
        self.fresh = true;
    }

    fn copy(&mut self, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource, at: (u32, u32), (width, height): (u32, u32)) {
        if at.0 >= width || at.1 >= height {
            return;
        }
        unsafe {
            if std::mem::take(&mut self.fresh) {
                if std::mem::replace(&mut self.used, true) {
                    crate::barstat::rb(list, &[transition(&self.card, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                }
                list.CopyResource(&self.card, &self.uploads[self.turn].0);
                crate::barstat::rb(list, &[transition(&self.card, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&self.card),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: self.format,
                            Width: self.width,
                            Height: self.height,
                            Depth: 1,
                            RowPitch: self.pitch,
                        },
                    },
                },
            };
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(back),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let part = D3D12_BOX {
                left: 0,
                top: 0,
                front: 0,
                right: self.width.min(width - at.0),
                bottom: self.draw_h.min(self.height).min(height - at.1),
                back: 1,
            };
            list.CopyTextureRegion(&to, at.0, at.1, 0, &from, Some(&part));
        }
    }
}

pub(super) struct Panel {
    /// Shown, and the frame after it was shown has come.
    running: bool,
    since: Instant,
    frames: u32,
    last: Instant,
    times: Times,
    cost: Duration,
    before: Counters,
    rows: Vec<StatRow>,
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
    output: (u32, u32),
    history: Vec<Vec<f32>>,
    cpu: Option<((u64, u64, u64), Instant)>,
    faults: Option<(u32, Instant)>,
}

impl Panel {
    pub(super) fn new() -> Panel {
        watch_f3();
        let now = Instant::now();
        Panel {
            running: false,
            since: now,
            frames: 0,
            last: now,
            times: Times::new(TIMES),
            cost: Duration::ZERO,
            before: Counters::default(),
            rows: Vec::new(),
            changed: false,
            buffers: None,
            failed: false,
            output: (0, 0),
            history: vec![Vec::new(); GRAPHS],
            cpu: None,
            faults: None,
        }
    }

    fn sample(&mut self, fps: f64, host: &Host) -> Pc {
        let now = (cpu_times(), Instant::now());
        let cores = std::thread::available_parallelism().map_or(1, |n| n.get()) as f64;
        let (cpu_game, cpu_pc) = match self.cpu.replace(now) {
            Some((before, at)) => cpu_percent(before, now.0, (now.1 - at).as_secs_f64(), cores),
            None => (0.0, 0.0),
        };
        let (free, total, commit_left) = pc_memory();
        let game = game_memory();
        let faults_per_s = match self.faults.replace((game.faults, now.1)) {
            Some((was, at)) => f64::from(game.faults.wrapping_sub(was)) / (now.1 - at).as_secs_f64().max(1e-3),
            None => 0.0,
        };
        let vram = host.video_memory().unwrap_or_default();
        let [budget, used, ..] = vram;
        let ratio = |a: u64, b: u64| if b == 0 { 0.0 } else { a as f32 / b as f32 };
        let samples = [(fps / 60.0) as f32, (cpu_game / 100.0) as f32, ratio(game.commit, total), ratio(used, budget)];
        for (graph, sample) in self.history.iter_mut().zip(samples) {
            if graph.len() == HISTORY {
                graph.remove(0);
            }
            graph.push(sample);
        }
        let beside = (crate::titlewrite::copies_on(), crate::titlewrite::stores_on());
        Pc { cpu_game, cpu_pc, free, total, commit_left, game, faults_per_s, vram, pressure: crate::residency::pressured(), beside }
    }

    pub(super) fn frame(&mut self, line: bool) {
        if let Some(kind) = flush_pressed() {
            crate::resource::ask_flush(kind);
        }
        if !shown().load(Ordering::Relaxed) {
            self.running = false;
            return;
        }
        let now = Instant::now();
        if !std::mem::replace(&mut self.running, true) {
            // Shown again: nothing of the time it was hidden is counted.
            (self.since, self.last, self.frames, self.before) = (now, now, 0, Counters::now());
            (self.cpu, self.faults) = (None, None);
            self.times.clear();
            return;
        }
        // One interval a frame, so `frames` intervals span `since..now`.
        self.frames += 1;
        self.times.push(((now - self.last).as_secs_f64() * 1e3) as f32);
        self.last = now;
        let elapsed = now - self.since;
        if elapsed < EVERY && !(line && elapsed * 2 >= EVERY) {
            return;
        }
        let Some(host) = super::host() else { return };
        let frames = f64::from(self.frames);
        let c = Counters::now().since(&mut self.before, frames);
        let cost = self.cost.as_secs_f64() * 1e6 / frames;
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let pc = self.sample(fps(ms), host);
        let window = self.times.stats(WINDOW_MS);
        self.rows = build_rows(&c, ms, window, cost, &pc, self.output);
        self.changed = true;
        (self.since, self.frames) = (now, 0);
        self.cost = now.elapsed();
    }

    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
    ) {
        if !shown().load(Ordering::Relaxed) || self.rows.is_empty() || self.failed {
            return;
        }
        let began = Instant::now();
        self.output = (width, height);
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let pct = scale_pct(height);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.pct) != (format, pct)) {
            if let Some(old) = self.buffers.take() {
                // The card may still read them for the frames in flight.
                super::retire(old);
            }
            self.buffers = Buffers::new(host, Kind::Stats, format, pct);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        let Some(buffers) = &mut self.buffers else { return };
        if std::mem::take(&mut self.changed) {
            if let Some((pic, draw_h)) = render_stats(&self.rows, &self.history, pct, format, buffers.pitch as usize) {
                buffers.draw_h = draw_h;
                buffers.upload(pic);
            }
        }
        let margin = s(10, pct);
        let x = margin.min(width.saturating_sub(buffers.width));
        let y = margin.min(height.saturating_sub(buffers.draw_h.min(buffers.height)));
        buffers.copy(&list.list, back, (x, y), (width, height));
        self.cost += began.elapsed();
    }
}

const NOTICE_FOR: Duration = Duration::from_secs(30);
const NOTICE_COLUMNS: u32 = 52;

pub(super) struct Notice {
    lines: Vec<String>,
    kind: Kind,
    since: Option<Instant>,
    buffers: Option<Buffers>,
    written: bool,
    done: bool,
}

impl Notice {
    pub(super) fn new() -> Notice {
        let warmup = super::menu::warmup_seconds().map(super::menu::warmup_notice).unwrap_or_default();
        let mut start = crate::start_notice::lines();
        if !start.is_empty() {
            start.push(String::new());
        }
        let lines: Vec<String> =
            start.into_iter().chain(warmup).chain(crate::streamline::notice()).map(|l| l.to_ascii_uppercase()).collect();
        let columns = lines.iter().map(|l| l.len() as u32).max().unwrap_or(0).min(NOTICE_COLUMNS);
        let kind = Kind::Notice(columns, lines.len() as u32);
        Notice { done: lines.is_empty(), lines, kind, since: None, buffers: None, written: false }
    }

    pub(super) fn showing(&self) -> bool {
        !self.done
    }

    pub(super) fn draw(&mut self, host: &Host, list: &HostList, back: &ID3D12Resource, (width, height): (u32, u32), format: DXGI_FORMAT) {
        if self.done {
            return;
        }
        let since = *self.since.get_or_insert_with(Instant::now);
        if since.elapsed() > NOTICE_FOR {
            if let Some(old) = self.buffers.take() {
                // The card may still read them for the frames in flight.
                super::retire(old);
            }
            self.done = true;
            return;
        }
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let pct = scale_pct(height);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.pct) != (format, pct)) {
            if let Some(old) = self.buffers.take() {
                // The card may still read them for the frames in flight.
                super::retire(old);
            }
            self.buffers = Buffers::new(host, self.kind, format, pct);
            self.written = false;
            if self.buffers.is_none() {
                self.done = true;
                return;
            }
        }
        let Some(buffers) = &mut self.buffers else { return };
        if !std::mem::replace(&mut self.written, true) {
            if let Some(pic) = render_notice(&self.lines, self.kind, pct, format, buffers.pitch as usize) {
                buffers.upload(pic);
            }
        }
        let at = (width.saturating_sub(buffers.width) / 2, s(18, pct));
        buffers.copy(&list.list, back, at, (width, height));
    }
}

pub(super) fn advisor_shown() -> &'static AtomicBool {
    static SHOWN: OnceLock<AtomicBool> = OnceLock::new();
    SHOWN.get_or_init(|| AtomicBool::new(crate::switch::on("VICTORY_ADVISOR")))
}

const ADVICE_LINES: usize = 7;

fn f2_pressed() -> bool {
    static DOWN: AtomicBool = AtomicBool::new(false);
    let down = unsafe { GetAsyncKeyState(i32::from(VK_F2)) } < 0;
    if DOWN.swap(down, Ordering::Relaxed) || !down {
        return false;
    }
    let mut process = 0;
    unsafe { GetWindowThreadProcessId(GetForegroundWindow(), &mut process) };
    process == std::process::id()
}

const FIRST_START_FOR: Duration = Duration::from_secs(60);
const FIRST_START: [&str; 2] = [
    "SHOWN FOR 1 MINUTE ON THE FIRST START OF A NEW BUILD, TO SAY WHAT",
    "THE GAME IS DOING. KEEP IT ON: F2, OR F1 > WHAT LIMITS FPS (F2)",
];

fn first_start_of_build() -> bool {
    if std::env::var_os("VICTORY_ADVISOR_FIRST").is_some_and(|v| v == "0") {
        return false;
    }
    let Some(home) = std::env::var_os("LOCALAPPDATA") else { return false };
    let build: String = crate::build_name().chars().map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '-' { c } else { '_' }).collect();
    let mark = std::path::Path::new(&home).join("victory").join("advisor-shown").join(build);
    if mark.exists() {
        return false;
    }
    let _ = std::fs::create_dir_all(mark.parent().unwrap_or(&mark));
    let _ = std::fs::write(&mark, "the performance explainer was shown on this build's first start\r\n");
    true
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Sample {
    fps: f64,
    ms: f64,
    gpu_ms: f64,
    wait_ms: f64,
    making: u64,
    dropped: f64,
    vram: f64,
    budget: f64,
    cap: f64,
    rays: bool,
    dlss: Option<&'static str>,
    framegen: u32,
}

fn advice(s: &Sample) -> Vec<String> {
    let mut out = vec![format!("{:.0} FPS  ({:.1} MS PER FRAME)", s.fps, s.ms)];
    let mut add = |what: String, help: &str| {
        if out.len() + 2 <= ADVICE_LINES {
            out.push(what);
            out.push(format!("  TRY: {help}"));
        }
    };
    let capped = s.cap > 0.0 && s.fps >= s.cap * 0.95;
    let gpu = s.gpu_ms >= s.ms * 0.85 || s.wait_ms >= s.ms * 0.25;
    let gpu_help = if s.rays {
        "TURN OFF RAY TRACING IN F1, OR PICK A LOWER DLSS MODE"
    } else if matches!(s.dlss, Some("quality" | "dlaa") | None) {
        "SET DLSS TO BALANCED OR PERFORMANCE IN F1"
    } else if s.framegen < 2 {
        "TURN ON FRAME GENERATION IN F1"
    } else {
        "PICK A LOWER DLSS MODE OR A SMALLER RESOLUTION"
    };
    let gpu_line = |lead: &str| format!("{lead}: YOUR GPU IS FULLY BUSY ({:.0} OF EVERY {:.0} MS)", s.gpu_ms, s.ms);
    if s.making > 0 {
        add(
            format!("LIMIT: {} SHADERS STILL COMPILING (STUTTER, MISSING OBJECTS)", s.making),
            "WAIT, IT CLEARS BY ITSELF. RUN THE PRELOAD BEFORE PLAYING",
        );
        if gpu {
            add(gpu_line("ALSO"), gpu_help);
        }
    } else if capped {
        add(format!("LIMIT: THE FRAME RATE CAP ({:.0} FPS)", s.cap), "RAISE FRAME RATE CAP IN F1");
    } else if gpu {
        add(gpu_line("LIMIT"), gpu_help);
    } else {
        let help = if s.framegen < 2 {
            "TURN ON FRAME GENERATION IN F1. LOWER GRAPHICS WILL NOT HELP"
        } else {
            "CLOSE BACKGROUND APPS. LOWER GRAPHICS WILL NOT HELP"
        };
        let idle = (s.ms - s.gpu_ms).max(0.0);
        add(format!("LIMIT: YOUR CPU (THE GPU WAITS {idle:.0} OF EVERY {:.0} MS)", s.ms), help);
    }
    if s.budget > 0.0 && s.vram >= s.budget * 0.97 {
        add(
            format!("ALSO: VIDEO MEMORY IS FULL ({:.1} OF {:.1} GB)", s.vram, s.budget),
            "A LOWER DLSS MODE, OR CLOSE APPS THAT USE THE GPU",
        );
    }
    if s.making == 0 && s.dropped >= 1.0 {
        add(
            format!("NOTE: {:.0} DRAWS SKIPPED, THEIR SHADERS CANNOT BE CONVERTED YET", s.dropped),
            "NOTHING ON YOUR SIDE. A LATER BUILD FIXES THESE",
        );
    }
    out
}

pub(super) struct Advisor {
    since: Instant,
    frames: u32,
    before: Counters,
    lines: Vec<String>,
    changed: bool,
    buffers: Option<Buffers>,
    failed: bool,
    first: bool,
    first_since: Option<Instant>,
}

impl Advisor {
    fn on(&self) -> bool {
        advisor_shown().load(Ordering::Relaxed) || self.first
    }

    pub(super) fn new() -> Advisor {
        Advisor {
            since: Instant::now(),
            frames: 0,
            before: Counters::default(),
            lines: Vec::new(),
            changed: false,
            buffers: None,
            failed: false,
            first: first_start_of_build(),
            first_since: None,
        }
    }

    pub(super) fn frame(&mut self) {
        if f2_pressed() {
            let on = !self.on();
            advisor_shown().store(on, Ordering::Relaxed);
            self.first = false;
            self.changed = true;
        }
        if self.first_since.is_some_and(|at| at.elapsed() >= FIRST_START_FOR) {
            self.first = false;
            self.changed = true;
        }
        if !self.on() {
            self.frames = 0;
            return;
        }
        let now = Instant::now();
        if self.frames == 0 {
            (self.since, self.before) = (now, Counters::now());
        }
        self.frames += 1;
        let elapsed = now - self.since;
        if elapsed < EVERY || self.frames < 2 {
            return;
        }
        let Some(host) = super::host() else { return };
        let frames = f64::from(self.frames - 1);
        let c = Counters::now().since(&mut self.before, frames);
        let ms = elapsed.as_secs_f64() * 1e3 / frames;
        let [budget, used, _, _] = host.video_memory().unwrap_or_default();
        let gb = |bytes: u64| bytes as f64 / (1u64 << 30) as f64;
        let dlss = crate::streamline::upscaled_lately().map(|(mode, ..)| mode);
        let dlss = dlss.and_then(|m| {
            ["quality", "balanced", "performance", "ultraperformance", "dlaa"].into_iter().find(|k| m.eq_ignore_ascii_case(k))
        });
        let cap = std::env::var("VICTORY_MENU_FPS").ok().and_then(|v| v.parse::<f64>().ok()).filter(|&c| c < 1000.0);
        let sample = Sample {
            fps: 1e3 / ms.max(0.001),
            ms,
            gpu_ms: ms - (c[at::IDLE_US] / 1e3).min(ms),
            wait_ms: c[at::WAITS_US] / 1e3,
            making: crate::pipeline::making(),
            dropped: c[at::DROPPED],
            vram: gb(used),
            budget: gb(budget),
            cap: cap.unwrap_or(0.0),
            rays: std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1"),
            dlss,
            framegen: crate::streamline::shown_per_frame(),
        };
        self.lines = advice(&sample);
        self.changed = true;
        (self.since, self.frames) = (now, 1);
    }

    pub(super) fn draw(
        &mut self,
        host: &Host,
        list: &HostList,
        back: &ID3D12Resource,
        (width, height): (u32, u32),
        format: DXGI_FORMAT,
        notice: bool,
    ) {
        if notice || !self.on() || self.lines.is_empty() || self.failed {
            return;
        }
        if self.first && self.first_since.is_none() {
            self.first_since = Some(Instant::now());
        }
        #[cfg(feature = "diagnostics")]
        let _ours = crate::replay::record::unrecorded();
        let pct = scale_pct(height);
        if self.buffers.as_ref().is_none_or(|b| (b.format, b.pct) != (format, pct)) {
            if let Some(old) = self.buffers.take() {
                // The card may still read them for the frames in flight.
                super::retire(old);
            }
            self.buffers = Buffers::new(host, Kind::Advisor, format, pct);
            self.failed = self.buffers.is_none();
            self.changed = true;
        }
        let Some(buffers) = &mut self.buffers else { return };
        if std::mem::take(&mut self.changed) {
            let mut lines = self.lines.clone();
            if self.first && !advisor_shown().load(Ordering::Relaxed) {
                lines.extend(FIRST_START.map(str::to_owned));
            }
            if let Some((pic, draw_h)) = render_advisor(&lines, pct, format, buffers.pitch as usize) {
                buffers.draw_h = draw_h;
                buffers.upload(pic);
            }
        }
        let at = (width.saturating_sub(buffers.width) / 2, s(10, pct));
        buffers.copy(&list.list, back, at, (width, height));
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-6
    }

    #[test]
    fn frame_stats_of_one_to_a_hundred() {
        // 1..=100 ms, shuffled: avg 50.5, median (50 + 51) / 2, p95 95, p99 99.
        let mut times: Vec<f32> = (1..=100).map(|i| ((i * 37) % 100 + 1) as f32).collect();
        let s = frame_stats(&mut times).unwrap();
        assert_eq!(s.frames, 100);
        assert!(close(s.span_ms, 5050.0));
        assert!(close(s.avg_ms, 50.5));
        assert!(close(s.median_ms, 50.5));
        assert!(close(s.p95_ms, 95.0));
        assert!(close(s.p99_ms, 99.0));
        assert!(close(s.longest_ms, 100.0));
    }

    #[test]
    fn frame_stats_small_and_odd() {
        assert_eq!(frame_stats(&mut []), None);
        let one = frame_stats(&mut [16.0]).unwrap();
        assert!(close(one.median_ms, 16.0) && close(one.p95_ms, 16.0) && close(one.p99_ms, 16.0));
        // Odd count: the middle value; one hitch sets p95, p99 and the longest.
        let s = frame_stats(&mut [10.0, 30.0, 20.0, 10.0, 100.0]).unwrap();
        assert!(close(s.median_ms, 20.0));
        assert!(close(s.avg_ms, 34.0));
        assert!(close(s.p95_ms, 100.0) && close(s.p99_ms, 100.0) && close(s.longest_ms, 100.0));
        // Even count: the mean of the middle two.
        let s = frame_stats(&mut [4.0, 1.0, 3.0, 2.0]).unwrap();
        assert!(close(s.median_ms, 2.5));
    }

    #[test]
    fn steady_frames_with_rare_hitches() {
        // 990 frames of 16 ms and 10 of 50 ms: the median stays 16, p99 sees
        // the hitches (the 991st value), p95 does not.
        let mut times = vec![16.0f32; 990];
        times.extend([50.0f32; 10]);
        times.rotate_left(333);
        let s = frame_stats(&mut times).unwrap();
        assert!(close(s.median_ms, 16.0));
        assert!(close(s.p95_ms, 16.0));
        assert!(close(s.p99_ms, 16.0), "nearest rank 990 of 1000 is still 16 ms");
        let mut times = vec![16.0f32; 989];
        times.extend([50.0f32; 11]);
        assert!(close(frame_stats(&mut times).unwrap().p99_ms, 50.0));
    }

    #[test]
    fn nearest_rank() {
        assert_eq!(rank(1, 99), 0);
        assert_eq!(rank(100, 95), 94);
        assert_eq!(rank(100, 99), 98);
        assert_eq!(rank(1000, 99), 989);
        assert_eq!(rank(10, 50), 4);
    }

    #[test]
    fn window_takes_the_newest_frames_covering_it() {
        let mut t = Times::new(4);
        assert_eq!(t.stats(100.0), None);
        for ms in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
            t.push(ms);
        }
        // Room for 4: 3, 4, 5, 6 kept. A 10 ms window takes 6 and 5 (11 ms).
        let s = t.stats(10.0).unwrap();
        assert_eq!(s.frames, 2);
        assert!(close(s.span_ms, 11.0));
        // A long window takes all four kept.
        let s = t.stats(1e9).unwrap();
        assert_eq!(s.frames, 4);
        assert!(close(s.span_ms, 18.0));
        assert!(close(s.median_ms, 4.5));
        // The ring itself is unchanged by the sort of its copy.
        assert!(close(t.stats(10.0).unwrap().span_ms, 11.0));
        t.clear();
        assert_eq!(t.stats(1e9), None);
    }

    #[test]
    fn window_allocates_once() {
        let mut t = Times::new(TIMES);
        for _ in 0..3 * TIMES {
            t.push(16.6);
        }
        let ring = t.ring.as_ptr();
        let s = t.stats(WINDOW_MS).unwrap();
        // 10 s of 16.6 ms frames: 603 of them (the last one crosses 10 s).
        assert_eq!(s.frames, 603);
        assert_eq!(t.scratch.capacity(), TIMES);
        assert_eq!(t.ring.as_ptr(), ring);
    }

    #[test]
    fn counters_count_from_the_higher_reading() {
        let mut before = Counters::default();
        before.0[0] = 100;
        before.0[1] = 50;
        let mut now = Counters::default();
        now.0[0] = 160;
        now.0[1] = 40; // a dip: counts nothing, and is not counted again
        let c = now.since(&mut before, 2.0);
        assert!(close(c[0], 30.0) && close(c[1], 0.0));
        assert_eq!((before.0[0], before.0[1]), (160, 50));
        now.0[1] = 70;
        let c = now.since(&mut before, 1.0);
        assert!(close(c[0], 0.0) && close(c[1], 20.0));
    }

    #[test]
    fn formatting() {
        assert_eq!(per_second(950.4), "950");
        assert_eq!(per_second(12_345.0), "12K");
        assert_eq!(per_second(1_500_000.0), "1.5M");
        assert_eq!(ms_mb(1234.0, 34_500_000.0), "1.2 ms 34.5 MB");
        assert_eq!(pair(59.84, 16.71), "59.8 / 16.7");
        assert!(close(fps(16.0), 62.5));
        assert!(close(fps(0.0), 0.0));
        assert!(close(gb(3 << 30), 3.0));
    }

    #[test]
    fn window_rows_say_their_span() {
        let rows = window_rows(frame_stats(&mut [500.0; 6]));
        let StatRow::Heading(title) = &rows[0] else { panic!("a heading first") };
        assert_eq!(title, "FRAMES, LAST 3 S");
        let rows = window_rows(frame_stats(&mut [100.0; 200]));
        let StatRow::Heading(title) = &rows[0] else { panic!("a heading first") };
        assert_eq!(title, "FRAMES, LAST 10 S", "never more than the window");
        let low = rows.iter().find_map(|r| match r {
            StatRow::Metric { label: "1% LOW FPS", value, .. } => Some(value.clone()),
            _ => None,
        });
        assert_eq!(low.as_deref(), Some("10.0"));
        assert_eq!(window_rows(None).len(), 2);
    }

    #[test]
    fn stats_rows_fit_the_box() {
        // Every row and the four graphs fit in the box at the smallest and
        // a large scale: the graphs are not cut.
        let pc = Pc::default();
        let rows = build_rows(&[0.0; COUNTERS], 16.6, frame_stats(&mut [16.6; 600]), 10.0, &pc, (1920, 1080));
        for pct in [95, 117, 156, 234, 275] {
            let (_, h) = box_size(Kind::Stats, pct);
            let mut y = s(3, pct).max(2) + s(7, pct);
            for r in &rows {
                y += match r {
                    StatRow::Metric { small: true, .. } => s(13, pct),
                    StatRow::Metric { .. } => s(15, pct),
                    StatRow::Divider => s(7, pct),
                    StatRow::Heading(_) => s(6, pct) + s(13, pct),
                };
            }
            let graphs = s(2, pct) + s(6, pct) + GRAPHS as u32 * (s(14, pct).max(10) + s(4, pct).max(2));
            assert!(y + graphs + s(4, pct) < h, "pct {pct}: {} of {h}", y + graphs);
        }
    }
}
