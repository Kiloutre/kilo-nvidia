//! Copies in the card's memory brought up to date beside the submitting thread
//! (`VICTORY_CARD_COPY_ASYNC=1`; live, read once per submission; off by default).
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
//!   makes the hashes' buffers, plans the hash passes (the job slots and `lazy`'s pieces, which
//!   the compare plan behind them reads), takes a pooled list and begins its meter, and in place
//!   of the list puts on the drawing queue a signal of fence A at the send's number and a wait
//!   for fence B at that number. Whatever the queue held before the send runs before it, and
//!   whatever comes after (the submission's lists, a relay fetch, the next submission) after it,
//!   exactly as with the list itself on the queue.
//! - The taking thread takes the bytes ([`send::take`], on the kept threads as before when
//!   large) and says so ([`Pending::wait_taken`]).
//! - The recording thread records the list (the sends, the changed words' pass, the hash passes),
//!   and puts it on a second drawing queue of ours behind a wait for fence A, then signals fence
//!   B. The card thus runs it where it ran before.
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

/// `VICTORY_CARD_COPY_ASYNC=1`. Read once per submission by [`Host::card_before`].
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::live_once!("VICTORY_CARD_COPY_ASYNC", ON, |live| crate::live::var_os(&live, "VICTORY_CARD_COPY_ASYNC")
        .is_some_and(|v| v == "1"))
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
/// threads worked; takes waited for at all.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// The frame-rate line's words on it, if anything went beside the submitting thread.
pub(super) fn line(frames: f64) {
    let s: [u64; 6] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    if s[0] == 0 {
        return;
    }
    let ms = |ns: u64| ns as f64 / 1e6 / frames;
    tracing::info!(
        "copies in the card's memory beside the submitting thread (VICTORY_CARD_COPY_ASYNC), per frame: {:.1} sends, \
         {:.2} ms handing them over, {:.2} ms waiting for their takes ({:.1} waited), the taking thread {:.2} ms, \
         the recording thread {:.2} ms",
        s[0] as f64 / frames,
        ms(s[1]),
        ms(s[2]),
        s[5] as f64 / frames,
        ms(s[3]),
        ms(s[4]),
    );
}

/// A hash pass planned by the submitting thread, recorded by the recording thread.
pub(super) enum Pass {
    /// [`card_batch_pass`] of `pieces` jobs from `first_job` (written already).
    Batch { buf: u64, before: u64, skew: u32, size: u32, first_job: u32, pieces: u32 },
    /// [`card_pass`] per run.
    Runs { buf: u64, before: u64, size: u32, runs: Vec<crate::shadow::CardSpan> },
}

/// What a plan keeps of a send handed over: whether its bytes are taken, and, once its list is
/// on the queue, the memory they were taken to (given back by `Host::card_done`).
pub(super) struct Pending {
    taken: Mutex<bool>,
    moved: std::sync::Condvar,
    kept: Mutex<(Option<send::Memory>, Vec<ID3D12Resource>)>,
}

// SAFETY: the memory's D3D12 objects are free-threaded; one owner at a time, under the mutex.
unsafe impl Send for Pending {}
// SAFETY: as above.
unsafe impl Sync for Pending {}

impl Pending {
    fn new() -> Pending {
        Pending { taken: Mutex::new(false), moved: std::sync::Condvar::new(), kept: Mutex::new((None, Vec::new())) }
    }

    /// Waits until the send's bytes are out of the CPU sides: from then on they may be written.
    pub(super) fn wait_taken(&self) {
        let began = std::time::Instant::now();
        let mut taken = self.taken.lock().unwrap_or_else(|e| e.into_inner());
        if *taken {
            return;
        }
        STATS[5].fetch_add(1, Ordering::Relaxed);
        while !*taken {
            taken = self.moved.wait(taken).unwrap_or_else(|e| e.into_inner());
        }
        STATS[2].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    fn set_taken(&self) {
        *self.taken.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.moved.notify_all();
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

/// One send handed over.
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
// submitting thread, then the taking thread, then the recording thread).
unsafe impl Send for Job {}

/// The fences and the way to the threads (the recording thread holds the second queue).
struct Engine {
    /// Signalled on the drawing queue where the list would have been put.
    a: ID3D12Fence,
    /// Signalled on our queue behind the list; the drawing queue waits for it.
    b: ID3D12Fence,
    /// The last number given, and the way to the taking thread, together.
    next: Mutex<(u64, std::sync::mpsc::Sender<Job>)>,
}

// SAFETY: free-threaded D3D12 objects; the sender is used under the mutex.
unsafe impl Send for Engine {}
// SAFETY: as above.
unsafe impl Sync for Engine {}

/// A job whose bytes are taken, for the recording thread: its send memory (or, with none, the
/// uploads its copies come from).
struct Taken(Job, Option<send::Own>, Vec<ID3D12Resource>);

// SAFETY: as [`Job`]; the memory has one owner at a time.
unsafe impl Send for Taken {}

/// What the recording thread holds: our queue, the fences, the way in.
struct Ours {
    queue: ID3D12CommandQueue,
    a: ID3D12Fence,
    b: ID3D12Fence,
    recording: std::sync::mpsc::Receiver<Taken>,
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
    let (to_taker, taking) = std::sync::mpsc::channel::<Job>();
    let (to_recorder, recording) = std::sync::mpsc::channel::<Taken>();
    let taker = std::thread::Builder::new().name("victory-card-take".into()).spawn(move || {
        guarded("taking", || {
            for job in taking {
                let (own, uploads) = take(job_host(), &job);
                job.pending.set_taken();
                if to_recorder.send(Taken(job, own, uploads)).is_err() {
                    fail(format_args!("the thread recording copies in the card's memory is gone"));
                }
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
            for Taken(job, own, uploads) in ours.recording.iter() {
                record(job_host(), &ours.queue, &ours.a, &ours.b, job, own, uploads);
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
    Some(Engine { a, b, next: Mutex::new((0, to_taker)) })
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
/// 2: the drawing queue does not wait for the list).
#[cfg(test)]
pub(super) static MUTANT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
fn mutant() -> u8 {
    MUTANT.load(Ordering::Relaxed)
}

/// The taking thread's part: the bytes out of the CPU sides. Without send memory (none could be
/// made), the copies are recorded from the CPU sides as the submitting thread does then.
fn take(host: &Host, job: &Job) -> (Option<send::Own>, Vec<ID3D12Resource>) {
    let began = std::time::Instant::now();
    #[cfg(test)]
    if mutant() == 1 {
        job.pending.set_taken();
        std::thread::sleep(std::time::Duration::from_millis(40));
    }
    let own = send::take(host, &job.dirty, None);
    if let Some(own) = &own {
        own.copied();
    }
    let mut uploads = Vec::new();
    if own.is_none() && job.dirty.iter().any(|(_, ranges)| !ranges.is_empty()) {
        let list = &job.list.1;
        let mut sent = Vec::new();
        // SAFETY: the job's open list, which only this thread touches now; live buffers, the
        // ranges inside them.
        unsafe {
            for (shadow, ranges) in &job.dirty {
                let Some((staging, before, _)) = shadow.card_sides() else {
                    continue;
                };
                if ranges.is_empty() {
                    continue;
                }
                if let Some(staging) = staging {
                    for &(a, b) in ranges.iter() {
                        list.CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64);
                    }
                } else {
                    uploads.push(host.snapshot_card_ranges(list, shadow, ranges));
                }
                if before.is_some() && !sent.iter().any(|(raw, _)| *raw == shadow.buffer.as_raw()) {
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
    }
    STATS[3].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
    (own, uploads)
}

/// The recording thread's part: the list recorded and put on our queue between the fences.
fn record(
    host: &Host,
    queue: &ID3D12CommandQueue,
    a: &ID3D12Fence,
    b: &ID3D12Fence,
    job: Job,
    own: Option<send::Own>,
    uploads: Vec<ID3D12Resource>,
) {
    let began = std::time::Instant::now();
    let Some(shared) = CARD_SHARED.get() else {
        fail(format_args!("copies in the card's memory handed over before their compare was made"));
    };
    let list = &job.list.1;
    // SAFETY: the job's open list, which only this thread touches now; live buffers (the plan
    // holds the copies, the job the memory), the ranges inside them; our queue and fences.
    let recorded = unsafe {
        (|| -> windows::core::Result<()> {
            if let Some(own) = &own {
                own.record(host, list, &job.dirty, |_| false, None);
            }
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

impl Host {
    /// The submitting thread's part of a send handed over ([`card_async`]): the hash passes
    /// planned (`out_counted` as `Host::card_record` keeps it), a pooled list taken and begun,
    /// and the fences put on the drawing queue in the list's place. The caller holds the order
    /// of the queue, if any. Returns the list (for the plan to give back) and what to wait for.
    pub(super) fn card_hand_over(
        &self,
        dirty: &[(Arc<Shadow>, DirtyRanges)],
        whole: &[Arc<Shadow>],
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
        let (allocator, list) = &sync;
        // SAFETY: the list's last run finished (it came back after its submission ran).
        let timed = unsafe {
            let reset = allocator.Reset().and_then(|()| list.Reset(allocator, None));
            if let Err(e) = reset {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            crate::cardmeter::begin(list, crate::cardmeter::Kind::Sync)
        };
        let pending = Arc::new(Pending::new());
        let job = Job { number: 0, dirty: dirty.to_vec(), list: sync.clone(), timed, passes, pending: pending.clone() };
        {
            let mut next = engine.next.lock().unwrap_or_else(|e| e.into_inner());
            next.0 += 1;
            let number = next.0;
            // SAFETY: our fences, the host's queue.
            let put = unsafe {
                before_send(&self.queue);
                self.queue.Signal(&engine.a, number).and_then(|()| {
                    #[cfg(test)]
                    if mutant() == 2 {
                        return Ok(());
                    }
                    self.queue.Wait(&engine.b, number)
                })
            };
            if let Err(e) = put {
                fail(format_args!("the queue could not be told to wait for copies in the card's memory ({e})"));
            }
            if next.1.send(Job { number, ..job }).is_err() {
                fail(format_args!("the thread taking copies in the card's memory is gone"));
            }
        }
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(began.elapsed().as_nanos() as u64, Ordering::Relaxed);
        (sync, pending)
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
