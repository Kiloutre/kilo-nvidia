//! A submission's preludes recorded beside the rest of its preparing
//! (`VICTORY_PRELUDE_BESIDE`, on unless `=0` since landing6; live, read once a submission).
//!
//! What a prelude records is settled when its list is planned, in order
//! ([`HostList::prepare_prelude`]: the states are moved and the barriers made
//! there); recording it ([`HostList::record_prelude`]) needs the plan alone,
//! and nothing the submitting thread does before the lists are sent needs
//! what is recorded. So the plans go on a [`Board`] as they are made, and
//! every [`EVERY`] of them a job goes to the kept threads
//! (`crate::shadow::run_detached`). Jobs and the submitting thread claim plans
//! off the board one by one; before the lists are sent (and before anything
//! is put in front of them) the submitting thread records what nobody began
//! and waits for what is begun, no more. It does not join as
//! `crate::shadow::Beside` does, which takes any job off the kept threads'
//! queue, the landings' merges too. A job that starts late finds nothing left
//! to claim and touches nothing but the board.
//!
//! A submission keeps the serial path (`record_preludes`) if a list is named
//! twice in it (its one prelude would be recorded by two threads, in either
//! order), and with no kept threads. A plan that detiles on the card
//! ([`detiles`]) stays on that path by itself: a staging buffer's detiling is
//! claimed by the first prelude that records it, so those are recorded in the
//! order they run, by the submitting thread, behind the loop as before. The
//! rest of its submission goes beside. A plan names a detiling only if one of
//! its staging buffers was made for the card (`VICTORY_GPU_DETILE`); an upload
//! due on the prelude (`VICTORY_PRELUDE_UPLOADS=1`) that is detiled on the PC
//! does not.

use super::{HostList, ID3D12CommandList, PreludeJob, PreludePlan, all_unique_ptrs, fail};
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

/// How many plans a job is handed over for, at the most.
const EVERY: usize = 4;

/// [`Board::next`] of a board nothing can be claimed off any more.
const SHUT: usize = usize::MAX / 2;

fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = tests::ON.get() {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    crate::live_once!("VICTORY_PRELUDE_BESIDE", ON, |live| crate::live::var_os(&live, "VICTORY_PRELUDE_BESIDE").is_none_or(|v| v != "0"))
}

/// Since the last line: submissions with preludes recorded so; their preludes;
/// those the submitting thread recorded at the join; jobs handed over;
/// nanoseconds it took handing over, at the join, and of those waiting for
/// what was begun; nanoseconds the other threads recorded. Then the
/// submissions kept serial: one list named twice (8), no kept threads (9),
/// every prelude detiles on the card (10). Then the preludes that detile on
/// the card, recorded by the submitting thread (11), and the submissions they
/// are of, whether the rest went beside or not (12). Then the submissions
/// that had no prelude (13).
static STATS: [AtomicU64; 14] = [const { AtomicU64::new(0) }; 14];

fn add(stat: usize, n: u64) {
    STATS[stat].fetch_add(n, Ordering::Relaxed);
}

/// [`STATS`], for the frame-rate line.
pub(super) fn line(frames: f64) {
    let n: [u64; 14] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    if n[0] + n[8] + n[9] + n[10] + n[13] == 0 {
        return;
    }
    let (each, ms) = (|i: usize| n[i] as f64 / frames, |i: usize| n[i] as f64 / 1e6 / frames);
    tracing::info!(
        "preludes recorded beside the submissions per frame (VICTORY_PRELUDE_BESIDE=1): {:.1} submissions with {:.1} preludes, {:.1} of \
         these recorded by the submitting thread at the join, {:.1} jobs handed over; the submitting thread {:.3} ms handing over, {:.3} ms \
         at the join ({:.3} waiting for what was begun); the other threads {:.2} ms recording; {:.1} submissions kept serial ({:.1} a list \
         named twice, {:.1} no kept threads, {:.1} every prelude detiles on the card); {:.1} preludes in {:.1} submissions on the \
         submitting thread as they detile on the card; {:.1} submissions had no prelude",
        each(0),
        each(1),
        each(2),
        each(3),
        ms(4),
        ms(5),
        ms(6),
        ms(7),
        each(8) + each(9) + each(10),
        each(8),
        each(9),
        each(10),
        each(11),
        each(12),
        each(13),
    );
}

#[derive(Default)]
struct Done {
    recorded: usize,
    panicked: bool,
}

struct Slot {
    job: UnsafeCell<Option<PreludeJob>>,
    made: UnsafeCell<Option<ID3D12CommandList>>,
}

/// A submission's plans, shared with the jobs that record them.
struct Board {
    /// One for each list of the submission.
    slots: Box<[Slot]>,
    /// The plans put down so far: those slots hold one.
    put: AtomicUsize,
    /// The next plan to claim.
    next: AtomicUsize,
    done: Mutex<Done>,
    moved: Condvar,
}

// SAFETY: a slot is written by the submitting thread before `put` counts it
// (released there, acquired by a claim), then by the one thread that claimed
// it, and again by the submitting thread once every claimed slot is recorded
// and none can be claimed any more. What a job names is free-threaded
// (`PreludeJob`).
unsafe impl Send for Board {}
// SAFETY: as above.
unsafe impl Sync for Board {}

impl Board {
    fn new(most: usize) -> Arc<Board> {
        Arc::new(Board {
            slots: (0..most).map(|_| Slot { job: UnsafeCell::new(None), made: UnsafeCell::new(None) }).collect(),
            put: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            done: Mutex::default(),
            moved: Condvar::new(),
        })
    }

    fn done(&self) -> MutexGuard<'_, Done> {
        self.done.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// A plan nobody has begun, to be recorded by the caller.
    fn claim(&self) -> Option<usize> {
        let mut next = self.next.load(Ordering::Acquire);
        loop {
            if next >= self.put.load(Ordering::Acquire) {
                return None;
            }
            match self.next.compare_exchange_weak(next, next + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Some(next),
                Err(now) => next = now,
            }
        }
    }

    /// Records the plan `i`, which the caller claimed.
    fn record(&self, i: usize) {
        let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: claimed, so put down and nobody else's; the list it names
            // lives: the submission waits for what is claimed ([`Preludes`]).
            let job = unsafe { &*self.slots[i].job.get() }.as_ref().expect("put down");
            // SAFETY: as above.
            unsafe { (*job.list).record_prelude(&job.plan) }
        }));
        let panicked = made.is_err();
        // SAFETY: the claimed slot, as above.
        unsafe { *self.slots[i].made.get() = made.ok().flatten() };
        let mut done = self.done();
        done.recorded += 1;
        done.panicked |= panicked;
        drop(done);
        self.moved.notify_all();
    }

    /// Waits until `begun` plans are recorded; whether a recording panicked.
    fn wait(&self, begun: usize) -> bool {
        crate::shadow::spin_for(crate::shadow::wait_spin(), || self.done.try_lock().is_ok_and(|done| done.recorded >= begun));
        let mut done = self.done();
        while done.recorded < begun {
            done = self.moved.wait(done).unwrap_or_else(|e| e.into_inner());
        }
        done.panicked
    }
}

/// The submitting thread's end of a [`Board`]. Dropped before it was joined
/// (a panic), it lets nothing more begin and waits for what is begun: the
/// lists the plans name are the submission's.
pub(super) struct Preludes {
    board: Arc<Board>,
    /// For each plan put down, its place among the submission's lists.
    runs: Vec<usize>,
    /// And where its prelude goes in what is sent.
    places: Vec<usize>,
    /// The plans a job was handed over for.
    handed: usize,
    /// The plans of the submission that detile and are recorded by the
    /// submitting thread ([`Preludes::detiling`]).
    line: usize,
    jobs: u64,
    handing_ns: u64,
    joined: bool,
}

/// For a submission of `runs`, if its preludes are recorded beside it.
pub(super) fn begin(runs: &[&HostList]) -> Option<Preludes> {
    if !on() {
        return None;
    }
    if let Some(why) = serial(runs) {
        add(why, 1);
        #[cfg(test)]
        tests::KEPT.set(tests::KEPT.get() + 1);
        return None;
    }
    Some(Preludes {
        board: Board::new(runs.len()),
        runs: Vec::new(),
        places: Vec::new(),
        handed: 0,
        line: 0,
        jobs: 0,
        handing_ns: 0,
        joined: false,
    })
}

/// Why a submission of `runs` stays serial whole (its place in [`STATS`]), if
/// it does: one list named twice, or no thread to record the preludes.
fn serial(runs: &[&HostList]) -> Option<usize> {
    let lists: Vec<usize> = runs.iter().map(|&list| std::ptr::from_ref(list) as usize).collect();
    if !all_unique_ptrs(&lists) {
        return Some(8);
    }
    (crate::shadow::kept_threads() == 0).then_some(9)
}

/// Whether `plan` records a detiling on the card: the order its prelude is
/// recorded in, against the others that detile the same staging buffer, counts.
/// (A staging buffer not made for the card names none, whatever the detiler:
/// `Staging::record_detile`.)
pub(super) fn detiles(plan: &PreludePlan) -> bool {
    plan.detiles.iter().any(|staging| staging.is_gpu()) || plan.uploads.iter().any(|(upload, _)| upload.staging().is_gpu())
}

impl Preludes {
    /// Puts down the plan of the submission's list `run`; whether a job is
    /// due for those put down ([`Preludes::hand_over`]).
    pub(super) fn put(&mut self, run: usize, job: PreludeJob) -> bool {
        let i = self.runs.len();
        // SAFETY: not counted by `put` yet, so nobody else's.
        unsafe { *self.board.slots[i].job.get() = Some(job) };
        self.board.put.store(i + 1, Ordering::Release);
        self.runs.push(run);
        i + 1 - self.handed >= EVERY
    }

    /// `n` plans of the submission detile and are recorded by the submitting
    /// thread ([`detiles`]).
    pub(super) fn detiling(&mut self, n: usize) {
        self.line = n;
    }

    /// Hands a job over for the plans put down since the last one, if any.
    pub(super) fn hand_over(&mut self) {
        if self.handed == self.runs.len() {
            return;
        }
        let began = Instant::now();
        self.handed = self.runs.len();
        self.jobs += 1;
        let board = self.board.clone();
        crate::shadow::run_detached(Box::new(move || {
            let began = Instant::now();
            let mut any = false;
            while let Some(i) = board.claim() {
                any = true;
                board.record(i);
            }
            if any {
                add(7, began.elapsed().as_nanos() as u64);
            }
        }));
        self.handing_ns += began.elapsed().as_nanos() as u64;
    }

    /// Leaves the place of the prelude of list `run` in `lists`, if it has one.
    pub(super) fn place(&mut self, run: usize, lists: &mut Vec<Option<ID3D12CommandList>>) {
        if self.runs.get(self.places.len()) == Some(&run) {
            self.places.push(lists.len());
            lists.push(None);
        }
    }

    /// Every prelude is recorded and in its place in `lists`, to which
    /// nothing was put in front since [`Preludes::place`].
    pub(super) fn join(mut self, lists: &mut [Option<ID3D12CommandList>]) {
        let n = self.runs.len();
        add(11, self.line as u64);
        add(12, u64::from(self.line > 0));
        #[cfg(test)]
        tests::DETILING.set(tests::DETILING.get() + self.line);
        if n == 0 {
            self.joined = true;
            add(if self.line > 0 { 10 } else { 13 }, 1);
            return;
        }
        let began = Instant::now();
        let mut own = 0;
        while let Some(i) = self.board.claim() {
            own += 1;
            self.board.record(i);
        }
        let waiting = Instant::now();
        let panicked = self.board.wait(n);
        let ended = Instant::now();
        // Every plan is claimed and recorded: the slots are this thread's.
        self.joined = true;
        assert!(!panicked, "the recording of a prelude panicked");
        assert_eq!(self.places.len(), n, "every prelude has a place");
        for (slot, &place) in self.board.slots.iter().zip(&self.places) {
            // SAFETY: as above.
            let made = unsafe { (*slot.made.get()).take() };
            if made.is_none() {
                fail(format_args!("a host state prelude did not record (VICTORY_PRELUDE_BESIDE)"));
            }
            lists[place] = made;
        }
        self.empty();
        add(0, 1);
        add(1, n as u64);
        add(2, own);
        add(3, self.jobs);
        add(4, self.handing_ns);
        add(5, (ended - began).as_nanos() as u64);
        add(6, (ended - waiting).as_nanos() as u64);
        #[cfg(test)]
        tests::JOINED.set(tests::JOINED.get() + n);
    }

    /// The plans are let go of here, not by a job that starts late. Only once
    /// none can be claimed and all claimed are recorded.
    fn empty(&self) {
        for slot in &self.board.slots {
            // SAFETY: as [`Preludes::join`].
            unsafe { *slot.job.get() = None };
        }
    }
}

impl Drop for Preludes {
    fn drop(&mut self) {
        if self.joined {
            return;
        }
        let begun = self.board.next.swap(SHUT, Ordering::AcqRel);
        self.board.wait(begun);
        self.empty();
        if !std::thread::panicking() {
            fail(format_args!("a submission went on without its preludes (VICTORY_PRELUDE_BESIDE)"));
        }
    }
}

#[cfg(test)]
pub(super) mod tests;
