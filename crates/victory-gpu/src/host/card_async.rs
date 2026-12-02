//! Copies in the card's memory brought up to date beside the submitting thread
//! (`VICTORY_CARD_COPY_ASYNC=1`, `2`, `3` or `4`, [`level`]; live, read once per submission; 2 by
//! default, `=0` rolls back to the submitting thread's own sends and compares).
//!
//! What the submitting thread did for them, about 9.5 ms of a 55 ms submission in game (all on
//! a core, `analysis/submit-frame-attribution-newbase-20261201.md`, "Card-memory copies,
//! split"): the dirty ranges gathered (0.6), their bytes taken out of the CPU sides into the
//! submission's own memory ([`send::take`], 3.6), the list that sends them and hashes the
//! pieces again recorded and put on the queue (3.6), the compare's plan and list (1.5).
//!
//! With the switch the submitting thread keeps what orders the submission against others,
//! and hands the rest to two threads of their own:
//!
//! - It gathers the dirty ranges (they are numbered in the queue's order, [`QUEUE_ORDER`]),
//!   makes the hashes' buffers, takes a pooled list and begins its meter, and in place of the
//!   list puts on the drawing queue a signal of fence A at the send's number and a wait for
//!   fence B at that number. Whatever the queue held before the send runs before it, and
//!   whatever comes after (the submission's lists, a relay fetch, the next submission) after it,
//!   exactly as with the list itself on the queue. Then it starts the take
//!   ([`Host::card_start_take`]) and plans the hash passes (the job slots and `lazy`'s pieces,
//!   which the compare plan behind them reads).
//! - The taking thread takes the bytes ([`send::take`], on the kept threads as before when
//!   large) and says so ([`Pending::wait_taken`]).
//! - The recording thread records the list (the sends, the changed words' pass, the hash passes)
//!   once the take is done, and puts it on a second drawing queue of ours behind a wait for
//!   fence A, then signals fence B. The card thus runs it where it ran before.
//! - At 2, the compare of a submission sent ahead is planned on the submitting thread (its slots,
//!   jobs and capture) but noted on a [`Tape`]; behind the submission's lists the submitting
//!   thread puts fences A and B at the compare's own number ([`Host::put_compare`]), and the
//!   recording thread plays the tape into the compare's list and runs it between them. Compares
//!   go to the recording thread in the order of the numbers, with the sends, so our queue never
//!   holds a later wait ahead of an earlier signal.
//! - At 3, as 2, with the bytes taken on the submitting thread in the hand-over: only the
//!   recording goes beside.
//!
//! What the bench found (`tests::bench_card_copies_and_compares_game_shaped`, with the lists'
//! sending made of real `ExecuteCommandLists`): calls to the runtime made on the submitting thread
//! while the take or the recording thread run take about twice as long. The lists' sending went
//! from about 3 ms a frame to 5–6 (1) and 8–10 (2), and the hand-over's own fences from 0.3 to 3
//! when the take ran under them (so the take starts behind them). What is left, card copies and
//! sending together: about −0.3 ms a frame at 1 and −1 at 2; 3 lost (+0.8).
//!
//! The submitting thread meanwhile records the compare and sends the submission's lists. It
//! waits for the take before anything writes a CPU side again: the placed copies' bytes (its
//! next step, moved behind the sending of the lists), and the next submission's refreshes
//! (this happens before the submission returns). Relay landings leave the ranges of sends
//! numbered after their fetch alone (`Shadow::card_merge_relay`), and a fetch numbered after
//! this send runs after the list on the card, so after the take.
//!
//! Not with what reads or places the sends otherwise: the copy check (`VICTORY_UPCOPY_CHECK`),
//! the upload queue (`upq`), bounded bulk slots (`bulk`), `VICTORY_SEND_OWN=0`, nor with
//! `VICTORY_SUBMIT_SPLIT`'s published submissions (their lists are recorded by the sender
//! already). Those submissions go as before.

use super::*;
use crate::shadow::{DirtyRanges, Shadow};
use std::sync::Arc;

/// `VICTORY_CARD_COPY_ASYNC`: 0 (off, the rollback), 1 (the sends beside the submitting thread),
/// 2 (the default, unset or any other value: and the compare of a submission sent ahead,
/// [`Compare`]; Bench shift 13 C1, live ABBA 2/0 4/4 rounds: about −1.5 ms a frame, card copies
/// 6.2 against 11.3 ms, pictures identical), 3 (as 2, but the bytes taken on
/// the submitting thread, in the hand-over: only the recording goes beside), 4 (as 2, the take's
/// long runs copied with non-temporal hints, `send::TAKE_NTA`, to leave the caches to the
/// runtime calls beside it). Read once per submission by [`Host::card_before`].
///
/// Why 3: the take is bound by the bandwidth into the send memory. Beside the submitting thread
/// it slowed that thread's own calls to the runtime about twice (the lists' sending, in the
/// bench: 2.7 to 5.3–8.4 ms a frame), which took back most of what it saved.
pub(super) fn level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    crate::live_once!("VICTORY_CARD_COPY_ASYNC", LEVEL, |live| {
        match crate::live::var_os(&live, "VICTORY_CARD_COPY_ASYNC") {
            Some(v) if v == "0" => 0,
            Some(v) if v == "1" => 1,
            Some(v) if v == "3" => 3,
            Some(v) if v == "4" => 4,
            _ => 2,
        }
    })
}

/// Whether this submission's sends can go beside the submitting thread (the switch read by the
/// caller): what else reads or places them is off, and the engine is made.
pub(super) fn usable(host: &Host, stream_now: bool) -> bool {
    send::own()
        && !upcheck::on()
        && !upq::on()
        && !(stream_now && bulk::on())
        && send::ready(host)
        && engine(host).is_some()
}

/// Since the last frame-rate line: sends handed over; nanoseconds of the submitting thread
/// handing them over, and waiting for their takes; nanoseconds the taking and the recording
/// threads worked; takes waited for at all; compares handed over (2), and the recording
/// thread's nanoseconds on them (also in 4).
pub(super) static STATS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// The frame-rate line's words on it, if anything went beside the submitting thread.
pub(super) fn line(frames: f64) {
    let s: [u64; 8] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    if s[0] == 0 && s[6] == 0 {
        return;
    }
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    tracing::info!(
        "copies in the card's memory beside the submitting thread (VICTORY_CARD_COPY_ASYNC), per frame: {:.1} sends, \
         {:.2} ms handing them over, {:.2} ms waiting for their takes ({:.1} waited), the taking thread {:.2} ms, \
         the recording thread {:.2} ms ({:.1} compares behind the lists, {:.2} ms of it)",
        s[0] as f64 / frames,
        ms(s[1]),
        ms(s[2]),
        s[5] as f64 / frames,
        ms(s[3]),
        ms(s[4]),
        s[6] as f64 / frames,
        ms(s[7]),
    );
}

/// A hash pass planned by the submitting thread, recorded by the recording thread.
pub(super) enum Pass {
    /// [`card_batch_pass`] of `pieces` jobs from `first_job` (written already).
    Batch { buf: u64, before: u64, skew: u32, size: u32, first_job: u32, pieces: u32 },
    /// [`card_pass`] per run.
    Runs { buf: u64, before: u64, size: u32, runs: Vec<crate::shadow::CardSpan> },
}

/// A command of the compare, noted on the submitting thread ([`Tape`]).
enum Op {
    /// The compare's root signature and pipeline (true: the batched one).
    Root(bool),
    Srv(u32, u64),
    Uav(u32, u64),
    /// Root constants (the first `n` of them) and a dispatch of `groups`.
    Dispatch { constants: [u32; 9], n: u8, groups: u32 },
    Barriers(Vec<ID3D12Resource>),
}

/// The compare's commands as [`record_card_compare`] makes them, played into its list by the
/// recording thread ([`play`]): the same commands in the same order.
#[derive(Default)]
pub(super) struct Tape(std::cell::RefCell<Vec<Op>>);

impl CardRec for Tape {
    unsafe fn root(&self, _shared: &CardShared, batch: bool) {
        self.0.borrow_mut().push(Op::Root(batch));
    }

    unsafe fn srv(&self, at: u32, gpu: u64) {
        self.0.borrow_mut().push(Op::Srv(at, gpu));
    }

    unsafe fn uav(&self, at: u32, gpu: u64) {
        self.0.borrow_mut().push(Op::Uav(at, gpu));
    }

    unsafe fn dispatch(&self, constants: &[u32], groups: u32) {
        let mut kept = [0u32; 9];
        assert!(constants.len() <= kept.len(), "the compare's constants are at most nine");
        kept[..constants.len()].copy_from_slice(constants);
        self.0.borrow_mut().push(Op::Dispatch { constants: kept, n: constants.len() as u8, groups });
    }

    unsafe fn uav_barriers(&self, targets: Vec<&ID3D12Resource>) {
        self.0.borrow_mut().push(Op::Barriers(targets.into_iter().cloned().collect()));
    }
}

/// Plays `tape` into `list`.
///
/// # Safety
/// An open list; the buffers the tape names are live.
unsafe fn play(tape: Tape, list: &ID3D12GraphicsCommandList, shared: &CardShared) {
    // SAFETY: the caller's.
    unsafe {
        for op in tape.0.into_inner() {
            match op {
                Op::Root(batch) => list.root(shared, batch),
                Op::Srv(at, gpu) => list.srv(at, gpu),
                Op::Uav(at, gpu) => list.uav(at, gpu),
                Op::Dispatch { constants, n, groups } => list.dispatch(&constants[..usize::from(n)], groups),
                Op::Barriers(targets) => list.uav_barriers(targets.iter().collect()),
            }
        }
    }
}

/// The compare of a submission sent ahead, noted on the submitting thread
/// (`VICTORY_CARD_COPY_ASYNC=2`): its pooled list (the plan gives it back) and its commands.
/// [`Host::put_compare`] puts it on the queue behind the submission's lists.
pub(super) struct Compare {
    list: Prelude,
    tape: Tape,
}

// SAFETY: D3D12 objects are free-threaded; the tape is touched by one thread at a time (the
// submitting thread notes it, the recording thread plays it).
unsafe impl Send for Compare {}

impl Compare {
    pub(super) fn new(list: Prelude, tape: Tape) -> Compare {
        Compare { list, tape }
    }

    /// Recorded into its list, closed (on whichever thread calls).
    fn record(self) -> windows::core::Result<ID3D12CommandList> {
        let Some(shared) = CARD_SHARED.get() else {
            fail(format_args!("a compare of copies in the card's memory noted before it was made"));
        };
        let (allocator, list) = &self.list;
        // SAFETY: the list's last run finished (it came back after its submission ran); the
        // plan holds the buffers the tape names.
        unsafe {
            allocator.Reset()?;
            list.Reset(allocator, None)?;
            let timed = crate::cardmeter::begin(list, crate::cardmeter::Kind::Check);
            play(self.tape, list, shared);
            crate::cardmeter::end(list, timed);
            list.Close()?;
        }
        list.cast()
    }

    /// Recorded here, for a submission not sent ahead (its place is in its lists' sending).
    pub(super) fn record_here(self) -> ID3D12CommandList {
        match self.record() {
            Ok(list) => list,
            Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
        }
    }
}

/// What a plan keeps of a send handed over: whether its bytes are taken (and, for the recording
/// thread, what they were taken to), and, once its list is on the queue, the memory they were
/// taken to (given back by `Host::card_done`).
pub(super) struct Pending {
    /// Taken; what the taking thread made of the send, until the recording thread has it.
    state: Mutex<(bool, Option<Took>)>,
    moved: std::sync::Condvar,
    kept: Mutex<(Option<send::Memory>, Vec<ID3D12Resource>)>,
}

// SAFETY: the memory's D3D12 objects are free-threaded; one owner at a time, under the mutex.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

/// What the taking thread made of a send: its memory, or, with none (none could be made), the
/// bytes of the copies without a staging buffer snapshotted into uploads of their own.
struct Took(Option<send::Own>, Vec<Fallback>);

/// A copy's sends without send memory, as the submitting thread records them then.
enum Fallback {
    /// Copied from its staging buffer when the card runs the list.
    Staging(Arc<Shadow>, DirtyRanges),
    /// Its ranges' bytes, one after another in the upload.
    Upload(Arc<Shadow>, DirtyRanges, ID3D12Resource),
}

impl Pending {
    fn new() -> Pending {
        Pending {
            state: Mutex::new((false, None)),
            moved: std::sync::Condvar::new(),
            kept: Mutex::new((None, Vec::new())),
        }
    }

    /// Waits until the send's bytes are out of the CPU sides: from then on they may be written.
    pub(super) fn wait_taken(&self) {
        let began = std::time::Instant::now();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 {
            return;
        }
        STATS[5].fetch_add(1, Ordering::Relaxed);
        while !state.0 {
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        STATS[2].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// The bytes said taken before they are (mutant 1 of the tests).
    #[cfg(test)]
    fn set_taken(&self) {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).0 = true;
        self.moved.notify_all();
    }

    /// The taking thread's: what the bytes were taken to (and so, taken).
    fn set_took(&self, took: Took) {
        {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            state.1 = Some(took);
            state.0 = true;
        }
        self.moved.notify_all();
    }

    /// The recording thread's: waits for the take, and has what it made.
    fn took(&self) -> Took {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(took) = state.1.take() {
                return took;
            }
            state = self.moved.wait(state).unwrap_or_else(|e| e.into_inner());
        }
    }

    fn keep(&self, memory: Option<send::Memory>, uploads: Vec<ID3D12Resource>) {
        *self.kept.lock().unwrap_or_else(|e| e.into_inner()) = (memory, uploads);
    }

    /// The submission has run (`Host::card_done`): its send memory goes back.
    pub(super) fn give_back(&self) {
        let (memory, uploads) = std::mem::take(&mut *self.kept.lock().unwrap_or_else(|e| e.into_inner()));
        if let Some(memory) = memory {
            send::give_back(memory);
        }
        drop(uploads);
    }
}

/// A send's take, given to the taking thread as soon as its dirty ranges are gathered
/// ([`Host::card_start_take`]).
struct TakeJob {
    dirty: Vec<(Arc<Shadow>, DirtyRanges)>,
    pending: Arc<Pending>,
}

// SAFETY: as [`Job`].
unsafe impl Send for TakeJob {}

/// One send handed over, for the recording thread.
struct Job {
    /// The fences' value for it.
    number: u64,
    dirty: Vec<(Arc<Shadow>, DirtyRanges)>,
    /// Open, its meter begun.
    list: Prelude,
    timed: crate::cardmeter::Span,
    passes: Vec<Pass>,
    pending: Arc<Pending>,
}

// SAFETY: D3D12 objects are free-threaded; a job is touched by one thread at a time (the
// submitting thread, then the recording thread).
unsafe impl Send for Job {}

/// The fences and the way to the threads (the recording thread holds the second queue).
struct Engine {
    /// Signalled on the drawing queue where the list would have been put.
    a: ID3D12Fence,
    /// Signalled on our queue behind the list; the drawing queue waits for it.
    b: ID3D12Fence,
    /// The way to the taking thread.
    taking: Mutex<std::sync::mpsc::Sender<TakeJob>>,
    /// The last number given, and the way to the recording thread, together: our queue gets its
    /// waits in the order of the numbers (else a compare's wait would hold a send the drawing
    /// queue waits for).
    next: Mutex<(u64, std::sync::mpsc::Sender<Work>)>,
}

// SAFETY: free-threaded D3D12 objects; the senders are used under their mutexes.
unsafe impl Send for Engine {}
// SAFETY: as above.
unsafe impl Sync for Engine {}

/// What the recording thread is given, in the order of the numbers.
enum Work {
    /// A send, recorded once its take is done.
    Send(Job),
    /// A compare at its number.
    Compare(u64, Compare),
}

// SAFETY: as [`Job`] and [`Compare`].
unsafe impl Send for Work {}

/// What the recording thread holds: our queue, the fences, the way in.
struct Ours {
    queue: ID3D12CommandQueue,
    a: ID3D12Fence,
    b: ID3D12Fence,
    recording: std::sync::mpsc::Receiver<Work>,
}

// SAFETY: free-threaded D3D12 objects, used by the recording thread alone.
unsafe impl Send for Ours {}

fn engine(host: &Host) -> Option<&'static Engine> {
    static ENGINE: OnceLock<Option<Engine>> = OnceLock::new();
    ENGINE.get_or_init(|| make_engine(host)).as_ref()
}

fn make_engine(host: &Host) -> Option<Engine> {
    // SAFETY: plain object creation.
    let made = unsafe {
        (|| -> windows::core::Result<(ID3D12CommandQueue, ID3D12Fence, ID3D12Fence)> {
            let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                ..Default::default()
            })?;
            let a: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            let b: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok((queue, a, b))
        })()
    };
    let (queue, a, b) = match made {
        Ok(made) => made,
        Err(e) => {
            tracing::warn!(error = %e, "no queue for copies in the card's memory beside the submitting thread; they go as before");
            return None;
        }
    };
    let (to_taker, taking) = std::sync::mpsc::channel::<TakeJob>();
    let (to_recorder, recording) = std::sync::mpsc::channel::<Work>();
    let taker = std::thread::Builder::new().name("victory-card-take".into()).spawn(move || {
        guarded("taking", || {
            for job in taking {
                take(job_host(), &job.dirty, &job.pending);
            }
        })
    });
    if let Err(e) = taker {
        tracing::warn!(error = %e, "no thread to take copies in the card's memory; they go as before");
        return None;
    }
    let ours = Ours { queue, a: a.clone(), b: b.clone(), recording };
    let recorder = std::thread::Builder::new().name("victory-card-record".into()).spawn(move || {
        let ours = ours;
        guarded("recording", || {
            for work in ours.recording.iter() {
                match work {
                    Work::Send(job) => record(job_host(), &ours.queue, &ours.a, &ours.b, job),
                    Work::Compare(number, compare) => record_compare(&ours.queue, &ours.a, &ours.b, number, compare),
                }
            }
        })
    });
    if let Err(e) = recorder {
        // (The taking thread ends when the engine's sender goes with this.)
        tracing::warn!(error = %e, "no thread to record copies in the card's memory; they go as before");
        return None;
    }
    tracing::info!(
        "copies in the card's memory are taken and recorded beside the submitting thread, on a queue of their own \
         behind fences (VICTORY_CARD_COPY_ASYNC)"
    );
    Some(Engine { a, b, taking: Mutex::new(to_taker), next: Mutex::new((0, to_recorder)) })
}

fn job_host() -> &'static Host {
    match host_made() {
        Some(host) => host,
        None => fail(format_args!("copies in the card's memory handed over with no host")),
    }
}

/// A panic on the threads would leave the drawing queue waiting for ever: it ends the run.
fn guarded(what: &str, body: impl FnOnce()) {
    if let Err(panic) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(body)) {
        let text = panic
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| panic.downcast_ref::<String>().cloned())
            .unwrap_or_default();
        fail(format_args!("the thread {what} copies in the card's memory panicked: {text}"));
    }
}

/// For the tests: a deliberately broken engine (1: the take is said done before it is made;
/// 2: the drawing queue does not wait for the list; 3: nor for the compare; 4: the compare does
/// not wait for the submission's lists; 5: with `VICTORY_CARD_SYNC_JOIN`, a send handed over is
/// taken as joined, its fences left for the head of the submission's call, [`HELD`]).
#[cfg(test)]
pub(super) static MUTANT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// For the tests: whether the send being handed over is of a submission joining its upload list
/// ([`super::card_sync_join`]), set by `Host::card_record` (mutant 5).
#[cfg(test)]
pub(super) static JOINING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// For the tests: mutant 5's fences not put yet (their numbers), for `Host::put_held`.
#[cfg(test)]
static HELD: Mutex<Vec<u64>> = Mutex::new(Vec::new());

#[cfg(test)]
fn mutant() -> u8 {
    MUTANT.load(Ordering::Relaxed)
}

/// The taking thread's part: the bytes out of the CPU sides. Without send memory (none could be
/// made), the copies without a staging buffer have their ranges snapshotted into uploads, as the
/// submitting thread does then; the recording thread records their copies.
fn take(host: &Host, dirty: &[(Arc<Shadow>, DirtyRanges)], pending: &Pending) {
    let began = std::time::Instant::now();
    #[cfg(test)]
    if mutant() == 1 {
        pending.set_taken();
        std::thread::sleep(std::time::Duration::from_millis(40));
    }
    let own = send::take(host, dirty, None);
    if let Some(own) = &own {
        own.copied();
    }
    let mut fallbacks = Vec::new();
    if own.is_none() {
        for (shadow, ranges) in dirty {
            let Some((staging, _, _)) = shadow.card_sides() else {
                continue;
            };
            if ranges.is_empty() {
                continue;
            }
            if staging.is_some() {
                fallbacks.push(Fallback::Staging(shadow.clone(), ranges.clone()));
                continue;
            }
            let bytes: usize = ranges.iter().map(|&(a, b)| b - a).sum();
            let Some((upload, mapped)) = host.upload_buffer(bytes as u64) else {
                fail(format_args!("could not snapshot {bytes} dirty bytes of a copy in the card's memory"));
            };
            let mut at = 0;
            for &(a, b) in ranges.iter() {
                // SAFETY: the ranges lie in the copy (or, without a mirror, are read from title
                // memory); the upload has room for their sum.
                unsafe { shadow.card_read(a, mapped.add(at), b - a) };
                at += b - a;
            }
            fallbacks.push(Fallback::Upload(shadow.clone(), ranges.clone(), upload));
        }
    }
    STATS[3].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    pending.set_took(Took(own, fallbacks));
}

/// The copies of a send without send memory, into `list`, and the uploads they come from.
///
/// # Safety
/// An open list; live buffers, the ranges inside them.
unsafe fn record_fallbacks(list: &ID3D12GraphicsCommandList, fallbacks: Vec<Fallback>) -> Vec<ID3D12Resource> {
    let mut uploads = Vec::new();
    let mut sent: Vec<(*mut std::ffi::c_void, D3D12_RESOURCE_BARRIER)> = Vec::new();
    // SAFETY: the caller's.
    unsafe {
        for fallback in fallbacks {
            let shadow = match &fallback {
                Fallback::Staging(shadow, ranges) => {
                    let Some((Some(staging), _, _)) = shadow.card_sides() else {
                        continue;
                    };
                    for &(a, b) in ranges.iter() {
                        list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                    }
                    shadow.clone()
                }
                Fallback::Upload(shadow, ranges, upload) => {
                    let mut at = 0u64;
                    for &(a, b) in ranges.iter() {
                        list.CopyBufferRegion(&shadow.buffer, a as u64, upload, at, (b - a) as u64);
                        at += (b - a) as u64;
                    }
                    uploads.push(upload.clone());
                    shadow.clone()
                }
            };
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if hashed && !sent.iter().any(|(raw, _)| *raw == shadow.buffer.as_raw()) {
                sent.push((
                    shadow.buffer.as_raw(),
                    transition(&shadow.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                ));
            }
        }
        let sent: Vec<D3D12_RESOURCE_BARRIER> = sent.into_iter().map(|(_, b)| b).collect();
        if !sent.is_empty() {
            crate::barstat::rb(list, &sent);
        }
    }
    uploads
}

/// The recording thread's part: the list recorded and put on our queue between the fences.
fn record(host: &Host, queue: &ID3D12CommandQueue, a: &ID3D12Fence, b: &ID3D12Fence, job: Job) {
    // (The take, started before this send was handed over, is done first.)
    let Took(own, fallbacks) = job.pending.took();
    let began = std::time::Instant::now();
    let Some(shared) = CARD_SHARED.get() else {
        fail(format_args!("copies in the card's memory handed over before their compare was made"));
    };
    let list = &job.list.1;
    // SAFETY: the job's open list, which only this thread touches now; live buffers (the plan
    // holds the copies, the job the memory), the ranges inside them; our queue and fences.
    let recorded = unsafe {
        (|| -> windows::core::Result<()> {
            let uploads = match &own {
                Some(own) => {
                    own.record(host, list, &job.dirty, |_| false, None);
                    Vec::new()
                }
                None => record_fallbacks(list, fallbacks),
            };
            let mut bound_batch: Option<bool> = None;
            let differs_gpu = shared.differs.0.GetGPUVirtualAddress();
            let jobs_gpu = shared.jobs.0.GetGPUVirtualAddress();
            for pass in &job.passes {
                match pass {
                    &Pass::Batch { buf, before, skew, size, first_job, pieces } => {
                        if bound_batch != Some(true) {
                            list.SetComputeRootSignature(&shared.batch_root);
                            list.SetPipelineState(&shared.batch_pso);
                            list.SetComputeRootShaderResourceView(2, jobs_gpu);
                            list.SetComputeRootUnorderedAccessView(4, differs_gpu);
                            bound_batch = Some(true);
                        }
                        list.SetComputeRootShaderResourceView(1, buf);
                        list.SetComputeRootUnorderedAccessView(3, before);
                        let dispatches = card_batch_pass(list, skew, size, first_job, pieces, 0);
                        CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
                    }
                    Pass::Runs { buf, before, size, runs } => {
                        if bound_batch != Some(false) {
                            list.SetComputeRootSignature(&shared.root);
                            list.SetPipelineState(&shared.pso);
                            list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                            shared.bind_capture(list);
                            bound_batch = Some(false);
                        }
                        list.SetComputeRootShaderResourceView(1, *buf);
                        list.SetComputeRootUnorderedAccessView(2, *before);
                        CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                        for run in runs {
                            card_pass(list, run, *size, 0, 0, [0; 3]);
                        }
                    }
                }
            }
            crate::cardmeter::end(list, job.timed);
            list.Close()?;
            #[cfg(test)]
            if mutant() == 2 {
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
            queue.Wait(a, job.number)?;
            queue.ExecuteCommandLists(&[Some(list.cast()?)]);
            // (Kept before the signal: the plan is done only once the drawing queue is past it.)
            job.pending.keep(own.map(send::Own::memory), uploads);
            queue.Signal(b, job.number)?;
            Ok(())
        })()
    };
    if let Err(e) = recorded {
        fail(format_args!("host copies in the card's memory could not be brought up to date beside the submitting thread ({e})"));
    }
    STATS[4].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

/// The recording thread's part of a compare: recorded, and put on our queue between the
/// fences at `number`.
fn record_compare(queue: &ID3D12CommandQueue, a: &ID3D12Fence, b: &ID3D12Fence, number: u64, compare: Compare) {
    let began = std::time::Instant::now();
    let recorded = compare.record().and_then(|list| {
        #[cfg(test)]
        if mutant() == 3 {
            std::thread::sleep(std::time::Duration::from_millis(40));
        }
        // SAFETY: our queue and fences; a closed list whose buffers the plan holds.
        unsafe {
            #[cfg(test)]
            let wait = mutant() != 4;
            #[cfg(not(test))]
            let wait = true;
            if wait {
                queue.Wait(a, number)?;
            }
            queue.ExecuteCommandLists(&[Some(list)]);
            queue.Signal(b, number)
        }
    });
    if let Err(e) = recorded {
        fail(format_args!("the compare of host copies in the card's memory could not be put beside the submitting thread ({e})"));
    }
    let took = began.elapsed().as_nanos() as u64;
    STATS[4].fetch_add(took, Ordering::Relaxed);
    STATS[6].fetch_add(1, Ordering::Relaxed);
    STATS[7].fetch_add(took, Ordering::Relaxed);
}

impl Host {
    /// A send's take, given to the taking thread as soon as its dirty ranges are gathered (and
    /// numbered), where `Host::card_take_prepared` would have taken it: it runs while this thread
    /// plans the hash passes and the compare and sends the lists. The send is handed over next
    /// ([`Host::card_hand_over`]).
    pub(super) fn card_start_take(&self, dirty: &[(Arc<Shadow>, DirtyRanges)]) -> Arc<Pending> {
        let Some(engine) = engine(self) else {
            fail(format_args!("copies in the card's memory handed over with no engine"));
        };
        let pending = Arc::new(Pending::new());
        let job = TakeJob { dirty: dirty.to_vec(), pending: pending.clone() };
        if engine.taking.lock().unwrap_or_else(|e| e.into_inner()).send(job).is_err() {
            fail(format_args!("the thread taking copies in the card's memory is gone"));
        }
        pending
    }

    /// A compare noted for the recording thread (`VICTORY_CARD_COPY_ASYNC=2`), put where its
    /// list would have gone, behind the submission's lists on the drawing queue: a signal of
    /// fence A and a wait for fence B at its number. Called by the submitting thread after the
    /// lists' last `ExecuteCommandLists` and before the submission's own signal.
    pub(super) fn put_compare(&self, compare: Compare) {
        let Some(engine) = engine(self) else {
            fail(format_args!("a compare of copies in the card's memory handed over with no engine"));
        };
        let mut next = engine.next.lock().unwrap_or_else(|e| e.into_inner());
        next.0 += 1;
        let number = next.0;
        // SAFETY: our fences, the host's queue.
        let put = unsafe {
            self.queue.Signal(&engine.a, number).and_then(|()| {
                #[cfg(test)]
                if mutant() == 3 {
                    return Ok(());
                }
                self.queue.Wait(&engine.b, number)
            })
        };
        if let Err(e) = put {
            fail(format_args!("the queue could not be told to wait for the compare of copies in the card's memory ({e})"));
        }
        if next.1.send(Work::Compare(number, compare)).is_err() {
            fail(format_args!("the thread recording copies in the card's memory is gone"));
        }
    }

    /// The submitting thread's part of a send handed over ([`card_async`]): the hash passes
    /// planned (`out_counted` as `Host::card_record` keeps it), a pooled list taken and begun,
    /// and the fences put on the drawing queue in the list's place. The caller holds the order
    /// of the queue, if any. Returns the list (for the plan to give back) and what to wait for.
    pub(super) fn card_hand_over(
        &self,
        dirty: &[(Arc<Shadow>, DirtyRanges)],
        whole: &[Arc<Shadow>],
        started: Option<Arc<Pending>>,
        here: bool,
        out_counted: &mut bool,
    ) -> (Prelude, Arc<Pending>) {
        let began = std::time::Instant::now();
        let Some(engine) = engine(self) else {
            fail(format_args!("copies in the card's memory handed over with no engine"));
        };
        let Some(shared) = CARD_SHARED.get() else {
            fail(format_args!("copies in the card's memory handed over before their compare was made"));
        };
        let sync = CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_mut()
            .and_then(|w| w.sync.pop())
            .or_else(|| self.make_prelude());
        let Some(sync) = sync else {
            fail(format_args!("no host list to bring host copies in the card's memory up to date"));
        };
        // The calls to the runtime first: made while the take runs, they took several times as
        // long (the bench: 0.4 ms a send, against 0.1).
        let (allocator, list) = &sync;
        // SAFETY: the list's last run finished (it came back after its submission ran).
        let timed = unsafe {
            let reset = allocator.Reset().and_then(|()| list.Reset(allocator, None));
            if let Err(e) = reset {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            crate::cardmeter::begin(list, crate::cardmeter::Kind::Sync)
        };
        #[cfg(test)]
        PARTS[0].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // (Held until the job is on its way: the recording thread gets the numbers in order.)
        let mut next = engine.next.lock().unwrap_or_else(|e| e.into_inner());
        next.0 += 1;
        let number = next.0;
        #[cfg(test)]
        let held = mutant() == 5 && JOINING.load(Ordering::Relaxed);
        #[cfg(not(test))]
        let held = false;
        let put = if held {
            #[cfg(test)]
            HELD.lock().unwrap_or_else(|e| e.into_inner()).push(number);
            Ok(())
        } else {
            // SAFETY: our fences, the host's queue.
            unsafe {
                before_send(&self.queue);
                self.queue.Signal(&engine.a, number).and_then(|()| {
                    #[cfg(test)]
                    if mutant() == 2 {
                        return Ok(());
                    }
                    self.queue.Wait(&engine.b, number)
                })
            }
        };
        if let Err(e) = put {
            fail(format_args!("the queue could not be told to wait for copies in the card's memory ({e})"));
        }
        #[cfg(test)]
        PARTS[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // The take, while this thread plans the hash passes (and then the compare); or here (3).
        let pending = match started {
            Some(pending) => pending,
            None if here => {
                let pending = Arc::new(Pending::new());
                take(self, dirty, &pending);
                pending
            }
            None => self.card_start_take(dirty),
        };
        #[cfg(test)]
        PARTS[2].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        // The counts and the hash passes, as the list's recording makes them on this thread.
        for (_shadow, ranges) in dirty {
            let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
            crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
            crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            traffic::moved(traffic::UP, _shadow.span(), ranges.iter().copied());
        }
        let batch_enabled = card_batch();
        let jobs_cap = (shared.jobs.2 / 8) as u32;
        let mut passes = Vec::new();
        for (shadow, ranges) in dirty {
            let (Some(before), size) = (shadow.card_before_gpu(), shadow.card_hash_size()) else {
                continue;
            };
            let is_whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
            // (The sends are the submission's own: the pieces in fewer passes, as then.)
            let runs: Vec<crate::shadow::CardSpan> =
                if is_whole { vec![shadow.card_run(0, usize::MAX)] } else { shadow.card_piece_runs(ranges) };
            let runs = if lazy::on(shadow) && !is_whole { lazy::hold_back(shadow, runs) } else { runs };
            if runs.is_empty() {
                continue;
            }
            let total: u64 = runs.iter().map(|r| u64::from(r.pieces)).sum();
            if total == 0 {
                continue;
            }
            CARD_PASSES[1].fetch_add(total, Ordering::Relaxed);
            let buf = shadow.buffer_gpu();
            let batch = (batch_enabled && runs.len() > 1)
                .then(|| u32::try_from(total).ok())
                .flatten()
                .and_then(|t| Some((t, take_card_jobs(t, jobs_cap, out_counted)?)));
            if let Some((pieces, first_job)) = batch {
                // SAFETY: the jobs taken are this plan's, inside the ring's mapping.
                unsafe {
                    let mut out = (shared.jobs.1 as *mut [u32; 2]).add(first_job as usize);
                    for run in &runs {
                        for p in 0..run.pieces {
                            out.write([run.first + p, 0]);
                            out = out.add(1);
                        }
                    }
                }
                passes.push(Pass::Batch { buf, before, skew: runs[0].skew, size: size as u32, first_job, pieces });
            } else {
                passes.push(Pass::Runs { buf, before, size: size as u32, runs });
            }
        }
        #[cfg(test)]
        PARTS[3].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let job = Job { number, dirty: dirty.to_vec(), list: sync.clone(), timed, passes, pending: pending.clone() };
        if next.1.send(Work::Send(job)).is_err() {
            fail(format_args!("the thread recording copies in the card's memory is gone"));
        }
        drop(next);
        #[cfg(test)]
        PARTS[4].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        (sync, pending)
    }
}

/// Tests: the hand-over's time, cumulated at its steps (the list popped, reset and begun; the
/// fences on the queue; the take started; the passes planned; the job sent).
#[cfg(test)]
pub(super) static PARTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

#[cfg(test)]
impl Host {
    /// Mutant 5's held fences put on the drawing queue now, as the head of a submission's call.
    pub(super) fn put_held(&self) {
        let Some(engine) = engine(self) else {
            return;
        };
        for number in std::mem::take(&mut *HELD.lock().unwrap_or_else(|e| e.into_inner())) {
            // SAFETY: our fences, the host's queue.
            unsafe {
                self.queue.Signal(&engine.a, number).unwrap();
                self.queue.Wait(&engine.b, number).unwrap();
            }
        }
    }
}

/// The fence the drawing queue waits for, and the last value handed over (tests).
#[cfg(test)]
fn last_signalled(host: &Host) -> Option<(ID3D12Fence, u64)> {
    let engine = engine(host)?;
    Some((engine.b.clone(), engine.next.lock().unwrap().0))
}

#[cfg(test)]
mod tests;
