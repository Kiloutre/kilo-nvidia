//! Native bench (no game, no card): the heap side of the submissions' sends, in the shape the
//! game's log gives ("49.5 MB sent up in 14987 ranges" a frame), with the allocator of the
//! layer (mimalloc, this crate's global allocator), to see what stays in memory and what
//! `VICTORY_MI_PURGE_MS` changes. One arm a process (the option is read once):
//!
//! ```text
//! cargo test --release --locked --offline -p victory-gpu --lib heap_bench -- --ignored --nocapture --test-threads=1
//! VICTORY_MI_PURGE_MS=0   (same)
//! VICTORY_MI_PURGE_MS=100 (same)
//! ```
//!
//! A frame, paced at 60 a second (mimalloc's purge delay is in wall time):
//! - the refreshes note ~15,000 ranges in ~400 copies, each copy's list taken whole by
//!   `card_dirty` (a fresh Vec that grows by pushes, then `Arc<joined>`), kept for the relay's
//!   notes three frames;
//! - `take`: the real [`PlanBuffers`], [`TakeScratchGuard`], [`plan_dirty_ranges`],
//!   [`pack_copy_tasks_into`] and the kept threads ([`crate::land::each_under`]) copying the
//!   ~50 MB from a stand-in for title memory into a stand-in for the upload memory (both
//!   VirtualAlloc, as the real ones are not mimalloc's);
//! - the submission (its dirty lists, its plan) retired two frames later on another thread, as
//!   a fence's would be.
//!
//! Phases: A steady (300 frames); B a load-like burst (6 frames of 1.5 M ranges); C steady
//! (300); D steady with buffers the kept threads make (8 × 2 MiB a frame, freed by the
//! retiring thread; 120); E steady (300); F 3 s idle and a sweep; G 256 MiB made by a thread
//! that then waits, freed on this one, then steady (300); H that thread ended, steady (120).
//! After each: private bytes, working set (all and
//! private), mimalloc's committed bytes, and the frames' CPU time.

use super::*;

const COPIES: usize = 400;
const COPY_LEN: usize = 320 << 10;
const TITLE: usize = COPIES * COPY_LEN;
const UPLOAD: usize = 96 << 20;
const FRAME: std::time::Duration = std::time::Duration::from_micros(16_667);

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// Memory not of mimalloc's, committed and touched (title memory, upload memory).
struct Os(*mut u8, usize);

impl Os {
    fn new(len: usize, fill: u8) -> Self {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        // SAFETY: fresh pages of our own.
        let p = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        assert!(!p.is_null());
        // SAFETY: inside the allocation.
        unsafe { std::ptr::write_bytes(p, fill, len) };
        Self(p, len)
    }
}

impl Drop for Os {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: the base of our reservation.
        unsafe { VirtualFree(self.0.cast(), 0, MEM_RELEASE) };
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct Counters {
    private: u64,
    ws: u64,
    private_ws: u64,
    mi_committed: u64,
    mi_purged: u64,
    mi_purges: u64,
    cpu_ms: u64,
}

fn counters() -> Counters {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS_EX2};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
    // SAFETY: a zeroed plain struct, filled by the call for our own process.
    let mut c: PROCESS_MEMORY_COUNTERS_EX2 = unsafe { std::mem::zeroed() };
    c.cb = size_of::<PROCESS_MEMORY_COUNTERS_EX2>() as u32;
    // SAFETY: as above.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), (&raw mut c).cast(), c.cb) };
    let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut a, mut b, mut k, mut u) = (zero, zero, zero, zero);
    // SAFETY: four writable FILETIMEs.
    unsafe { GetProcessTimes(GetCurrentProcess(), &mut a, &mut b, &mut k, &mut u) };
    let t = |f: FILETIME| (u64::from(f.dwHighDateTime) << 32 | u64::from(f.dwLowDateTime)) / 10_000;
    let mi = crate::mipurge::stats().unwrap_or_default();
    Counters {
        private: c.PrivateUsage as u64,
        ws: c.WorkingSetSize as u64,
        private_ws: c.PrivateWorkingSetSize as u64,
        mi_committed: mi.committed,
        mi_purged: mi.purged,
        mi_purges: mi.purge_calls,
        cpu_ms: t(k) + t(u),
    }
}

/// A submission until it is retired: what `card_dirty` gave it and its plan.
struct Submission {
    _dirty: Vec<(usize, crate::shadow::DirtyRanges)>,
    _plan: PlanBuffers,
    _made: Vec<Vec<u8>>,
}

// SAFETY: plain owned buffers.
unsafe impl Send for Submission {}

struct Bench {
    rng: Rng,
    title: Os,
    upload: Os,
    /// Each copy's noted ranges (`Card::dirty`).
    noted: Vec<Vec<(usize, usize)>>,
    /// The relay's notes: each frame's joined lists, three frames kept.
    sent: std::collections::VecDeque<Vec<crate::shadow::DirtyRanges>>,
    retire: std::sync::mpsc::Sender<Submission>,
    in_flight: std::collections::VecDeque<Submission>,
    frame_us: Vec<u64>,
    sent_bytes: u64,
    sent_ranges: u64,
    frames: u64,
}

impl Bench {
    /// The refreshes of a frame: `ranges` ranges over the copies, four in five short (≤ 256
    /// bytes, sent as pairs), the rest 4-28 KB. Offsets run over a copy of `COPY_LEN` bytes, or
    /// more for the burst (whose bytes are read wrapped into the stand-in, [`Bench::submit`]).
    fn refresh(&mut self, ranges: usize) {
        let per_copy = ranges / COPIES;
        let span = COPY_LEN.max(per_copy * 4096);
        for copy in 0..COPIES {
            let mut at = (self.rng.below(64) * 4) as usize;
            for _ in 0..per_copy {
                let len = if self.rng.below(5) == 0 { 4096 + self.rng.below(24_576) as usize } else { 4 * (1 + self.rng.below(32) as usize) };
                if at + len > span {
                    at = (self.rng.below(64) * 4) as usize;
                }
                let r = (at, at + len);
                // `push_dirty_runs`
                match self.noted[copy].last_mut() {
                    Some(last) if r.0 <= last.1 && r.1 >= last.0 => *last = (last.0.min(r.0), last.1.max(r.1)),
                    _ => self.noted[copy].push(r),
                }
                at += len + 4 * (1 + self.rng.below(64) as usize);
            }
        }
    }

    /// `card_dirty`, then `take`: the frame's one submission.
    fn submit(&mut self, made: Vec<Vec<u8>>) {
        let mut dirty: Vec<(usize, crate::shadow::DirtyRanges)> = Vec::new();
        let mut notes = Vec::new();
        for (copy, noted) in self.noted.iter_mut().enumerate() {
            let mut ranges = std::mem::take(noted);
            if ranges.is_empty() {
                continue;
            }
            // `joined`
            if !ranges.is_sorted() {
                ranges.sort();
            }
            let mut out = 0;
            for i in 1..ranges.len() {
                let (from, to) = ranges[i];
                if from <= ranges[out].1 {
                    ranges[out].1 = ranges[out].1.max(to);
                } else {
                    out += 1;
                    ranges[out] = (from, to);
                }
            }
            ranges.truncate(out + 1);
            let ranges = std::sync::Arc::new(ranges);
            notes.push(std::sync::Arc::clone(&ranges));
            dirty.push((copy, ranges));
        }
        self.sent.push_back(notes);
        while self.sent.len() > 3 {
            self.sent.pop_front();
        }
        // `take`
        let mut scratch = TakeScratchGuard::take();
        let mut plan = PlanBuffers::take();
        let summary = plan_dirty_ranges(dirty.iter().map(|(_, r)| r.as_slice()), &mut plan, &mut scratch.0.chunk_plans);
        let base = self.upload.0 as usize;
        let room = self.upload.1 as u64;
        scratch.0.moves.reserve(plan.runs.len());
        for ((copy, _), c) in dirty.iter().zip(&plan.copies) {
            let from = self.title.0 as usize + copy * COPY_LEN;
            // (The burst's runs lie past the stand-ins: wrapped, the bytes are not the point.)
            let wrap = COPY_LEN - (32 << 10);
            scratch.0.moves.extend(
                plan.copy_runs(c).iter().map(|&(a, to, n)| (from + a % wrap, base + (to % (room - (64 << 10))) as usize, n.min(32 << 10))),
            );
        }
        pack_copy_tasks_into(&scratch.0.moves, &mut scratch.0.copy_pieces, &mut scratch.0.copy_tasks);
        let (pieces, tasks) = (&scratch.0.copy_pieces, &scratch.0.copy_tasks);
        crate::land::each_under(tasks.len(), &|i| {
            let (lo, hi) = tasks[i];
            for &(from, to, len) in &pieces[lo..hi] {
                // SAFETY: inside the two stand-ins.
                unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
            }
        });
        self.sent_bytes += summary.total_run_bytes;
        self.sent_ranges += dirty.iter().map(|(_, r)| r.len() as u64).sum::<u64>();
        drop(scratch);
        self.in_flight.push_back(Submission { _dirty: dirty, _plan: plan, _made: made });
        while self.in_flight.len() > 2 {
            let done = self.in_flight.pop_front().expect("in flight");
            self.retire.send(done).expect("retiring thread");
        }
    }

    /// Buffers the kept threads make in a frame and hand over (`n` of `bytes`, touched).
    fn made_on_kept_threads(n: usize, bytes: usize) -> Vec<Vec<u8>> {
        let out: Vec<std::sync::Mutex<Option<Vec<u8>>>> = (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        crate::land::each_under(n, &|i| {
            let mut v = vec![0u8; bytes];
            v.iter_mut().step_by(4096).for_each(|b| *b = 1);
            *out[i].lock().unwrap() = Some(v);
        });
        out.into_iter().filter_map(|m| m.into_inner().unwrap()).collect()
    }

    fn frame(&mut self, ranges: usize, made: (usize, usize)) {
        let began = std::time::Instant::now();
        self.refresh(ranges);
        let made = if made.0 > 0 { Self::made_on_kept_threads(made.0, made.1) } else { Vec::new() };
        self.submit(made);
        self.frames += 1;
        // The sweep, once a second, on this thread.
        if self.frames.is_multiple_of(60) {
            crate::mipurge::tick();
        }
        let took = began.elapsed();
        self.frame_us.push(took.as_micros() as u64);
        if let Some(rest) = FRAME.checked_sub(took) {
            std::thread::sleep(rest);
        }
    }
}

fn phase(bench: &mut Bench, name: &str, frames: usize, ranges: usize, made: (usize, usize), out: &mut String) {
    let before = counters();
    let (bytes0, ranges0) = (bench.sent_bytes, bench.sent_ranges);
    bench.frame_us.clear();
    for _ in 0..frames {
        bench.frame(ranges, made);
    }
    let after = counters();
    let mut us = bench.frame_us.clone();
    us.sort_unstable();
    let median = us[us.len() / 2];
    let mean = us.iter().sum::<u64>() / us.len() as u64;
    let mib = |b: u64| b as f64 / f64::from(1 << 20);
    let line = format!(
        "{name:<34} frames {frames:>4} | MB/frame {:>6.1} ranges/frame {:>8} | private {:>8.1} MiB  ws {:>8.1}  private_ws {:>8.1}  mi_committed {:>8.1}  mi_purged {:>8.1} in {:>6} | frame work us median {median:>6} mean {mean:>6} | process cpu ms/frame {:>6.2}\n",
        (bench.sent_bytes - bytes0) as f64 / 1e6 / frames as f64,
        (bench.sent_ranges - ranges0) / frames as u64,
        mib(after.private),
        mib(after.ws),
        mib(after.private_ws),
        mib(after.mi_committed),
        mib(after.mi_purged - before.mi_purged),
        after.mi_purges - before.mi_purges,
        (after.cpu_ms - before.cpu_ms) as f64 / frames as f64,
    );
    print!("{line}");
    out.push_str(&line);
}

fn snapshot(name: &str, out: &mut String) {
    let c = counters();
    let mib = |b: u64| b as f64 / f64::from(1 << 20);
    let line = format!(
        "{name:<34}             | private {:>8.1} MiB  ws {:>8.1}  private_ws {:>8.1}  mi_committed {:>8.1}
",
        mib(c.private),
        mib(c.ws),
        mib(c.private_ws),
        mib(c.mi_committed)
    );
    print!("{line}");
    out.push_str(&line);
}

#[test]
#[ignore = "bench: minutes of wall time, one allocator setting a process"]
fn heap_bench() {
    crate::mipurge::apply();
    let arm = std::env::var("VICTORY_MI_PURGE_MS").unwrap_or_else(|_| "unset".into());
    let (retire, retired) = std::sync::mpsc::channel::<Submission>();
    let retiring = std::thread::Builder::new()
        .name("retire".into())
        .spawn(move || {
            for s in retired {
                drop(s);
            }
        })
        .expect("retiring thread");
    let mut bench = Bench {
        rng: Rng(0x9e37_79b9_7f4a_7c15),
        title: Os::new(TITLE, 0x5a),
        upload: Os::new(UPLOAD, 0),
        noted: (0..COPIES).map(|_| Vec::new()).collect(),
        sent: Default::default(),
        retire,
        in_flight: Default::default(),
        frame_us: Vec::new(),
        sent_bytes: 0,
        sent_ranges: 0,
        frames: 0,
    };
    let mut out = format!("arm VICTORY_MI_PURGE_MS={arm}\n");
    let start = counters();
    out.push_str(&format!("start: private {} MiB ws {} MiB\n", start.private >> 20, start.ws >> 20));
    phase(&mut bench, "A steady", 300, 15_000, (0, 0), &mut out);
    phase(&mut bench, "B burst (1.5 M ranges)", 6, 1_500_000, (0, 0), &mut out);
    phase(&mut bench, "C steady after burst", 300, 15_000, (0, 0), &mut out);
    phase(&mut bench, "D steady + kept threads' 8x2 MiB", 120, 15_000, (8, 2 << 20), &mut out);
    phase(&mut bench, "E steady after D", 300, 15_000, (0, 0), &mut out);
    // Idle: no frames for 3 s, then one sweep (as a menu or a pause would be).
    std::thread::sleep(std::time::Duration::from_secs(3));
    crate::mipurge::tick();
    snapshot("F idle 3 s + one sweep", &mut out);
    // G: a thread that made buffers once (as at a load) and then waits, alive; they are freed
    // on this thread. Each is a page of its own (over 512 KiB), owned by the waiting thread.
    let (give, given) = std::sync::mpsc::channel::<Vec<Vec<u8>>>();
    let (wake, woken) = std::sync::mpsc::channel::<()>();
    let owner = std::thread::Builder::new()
        .name("made-once".into())
        .spawn(move || {
            let made: Vec<Vec<u8>> = (0..64).map(|_| vec![1u8; 4 << 20]).collect();
            give.send(made).expect("bench thread");
            let _ = woken.recv();
        })
        .expect("made-once thread");
    let made = given.recv().expect("made-once thread");
    snapshot("G0 256 MiB made by a waiting thread", &mut out);
    drop(made);
    phase(&mut bench, "G freed here; steady", 300, 15_000, (0, 0), &mut out);
    wake.send(()).expect("made-once thread");
    owner.join().expect("made-once thread");
    phase(&mut bench, "H its thread ended; steady", 120, 15_000, (0, 0), &mut out);
    drop(bench);
    retiring.join().expect("retiring thread");
    if let Ok(path) = std::env::var("VICTORY_HEAP_BENCH_OUT") {
        std::fs::write(path, out).expect("bench output");
    }
}

/// Copies with no CPU mirror over `title` (`VICTORY_MIRROR_LAZY`), `len` bytes each.
fn lazy_copies(title: usize, count: usize, len: usize) -> Vec<(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)> {
    (0..count)
        .map(|i| (Shadow::unbacked_lazy((title + i * len) as u64, len as u64), std::sync::Arc::new(Vec::new())))
        .collect()
}

#[test]
fn split_title_reads_are_the_title_bytes() {
    const LEN: usize = 1 << 20;
    let title = Os::new(3 * LEN, 0);
    for i in 0..3 * LEN {
        // SAFETY: inside the stand-in.
        unsafe { *title.0.add(i) = (i * 7 + i / 4096) as u8 };
    }
    let dirty = lazy_copies(title.0 as usize, 3, LEN);
    let mut out = vec![0xeeu8; 4 * LEN];
    let base = out.as_mut_ptr() as usize;
    // (copy, offset, bytes): long and short, cut in pieces and not; one past the copy's end,
    // whose rest reads as zeros (the card side's rounded size).
    let wanted = [(0, 0, 300_000), (1, 4096, 128 << 10), (2, 12, 40), (0, 700_000, 200_000), (2, LEN - 1000, 5000)];
    let mut runs = Vec::new();
    let mut at = 0;
    for &(copy, a, n) in &wanted {
        runs.push((title_run(copy, a), base + at, n));
        at += n;
    }
    let (mut pieces, mut tasks) = (Vec::new(), Vec::new());
    // SAFETY: the runs lie apart inside `out`.
    unsafe { read_title_runs(&dirty, &runs, &mut pieces, &mut tasks) };
    assert!(tasks.len() > 1);
    let mut at = 0;
    for &(copy, a, n) in &wanted {
        for k in 0..n {
            let want = if a + k < LEN {
                // SAFETY: inside the stand-in.
                unsafe { *title.0.add(copy * LEN + a + k) }
            } else {
                0
            };
            assert_eq!(out[at + k], want, "copy {copy} offset {}", a + k);
        }
        at += n;
    }
    assert!(out[at..].iter().all(|&b| b == 0xee));
}

/// The lazy send's long runs read from title memory: one after another on this thread (as
/// the lazy mirrors came), split on the kept threads (`VICTORY_LAZY_READ_SPLIT`), and, for
/// reference, the copies with a mirror (memory copies on the kept threads). The default run's
/// shape: 40 MB in 672 runs a frame.
#[test]
#[ignore = "bench"]
fn lazy_title_reads_bench() {
    const COPIES: usize = 400;
    const LEN: usize = 320 << 10;
    let title = Os::new(COPIES * LEN, 0x33);
    let dest = Os::new(64 << 20, 0);
    let dirty = lazy_copies(title.0 as usize, COPIES, LEN);
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut runs = Vec::new();
    let mut moves = Vec::new();
    let mut at = 0;
    for _ in 0..672 {
        let copy = rng.below(COPIES as u64) as usize;
        let n = 4096 + rng.below(116 << 10) as usize;
        let a = rng.below((LEN - n) as u64) as usize & !15;
        runs.push((title_run(copy, a), dest.0 as usize + at, n));
        moves.push((title.0 as usize + copy * LEN + a, dest.0 as usize + at, n));
        at += n.next_multiple_of(16);
    }
    let bytes: usize = runs.iter().map(|r| r.2).sum();
    let (mut pieces, mut tasks) = (Vec::new(), Vec::new());
    let time = |name: &str, f: &mut dyn FnMut()| {
        let mut ms: Vec<f64> = (0..120)
            .map(|_| {
                let t = std::time::Instant::now();
                f();
                t.elapsed().as_secs_f64() * 1e3
            })
            .collect();
        ms.sort_by(f64::total_cmp);
        println!("{name:<44} {:.1} MB in {} runs: median {:.2} ms, p90 {:.2} ms", bytes as f64 / 1e6, runs.len(), ms[60], ms[108]);
    };
    time("lazy, one after another (as before)", &mut || {
        for &(run, to, n) in &runs {
            // SAFETY: inside the stand-ins.
            unsafe { dirty[run >> TITLE_RUN_SHIFT].0.card_read(run & ((1 << TITLE_RUN_SHIFT) - 1), to as *mut u8, n) };
        }
    });
    time("lazy, split on the kept threads", &mut || {
        // SAFETY: the runs lie apart inside the stand-in.
        unsafe { read_title_runs(&dirty, &runs, &mut pieces, &mut tasks) };
    });
    let (mut p2, mut t2) = (Vec::new(), Vec::new());
    time("with a mirror: memory copies, kept threads", &mut || {
        pack_copy_tasks_into(&moves, &mut p2, &mut t2);
        crate::land::each_under(t2.len(), &|i| {
            let (lo, hi) = t2[i];
            for &(from, to, len) in &p2[lo..hi] {
                // SAFETY: inside the stand-ins.
                unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
            }
        });
    });
}
