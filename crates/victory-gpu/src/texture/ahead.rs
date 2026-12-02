//! First uploads of textures picked by index on a copy queue of their own
//! (`VICTORY_UPLOAD_AHEAD`): read, detiled and copied by threads of ours as
//! soon as the texture pass has made them, and the slots that wait for them
//! shown when the copy has run. Recorded into the pass's list, as every other
//! upload is, the copy ran with the frame that needs it, so a slot that shows
//! its texture only after its upload ([`crate::descriptor::host::show_after`])
//! was black or grey in that frame, and in the next.
//!
//! Only a texture that no list has used is taken: made in the last second,
//! in the common state, and never asked for an upload before
//! ([`crate::resource::HostTexture::ahead`]). It stays in the common state
//! (a copy queue's copies leave it there), from which the card's shaders read
//! it as any texture.
//!
//! The RTX 4070 run found that a dedicated upload COPY queue could double
//! DIRECT pass times (findings-rtx4070 §5.6). The optional admission control
//! uses the submitter's GPU wait share as a proxy for this contention, keeping
//! the first-upload path but limiting its backlog and spacing COPY submissions.

use std::collections::VecDeque;
use std::sync::atomic::{
    AtomicBool, AtomicU8, AtomicU64, AtomicUsize,
    Ordering::{AcqRel, Acquire, Relaxed, Release},
};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::Staging;
use crate::object::This;
use crate::resource::HostTexture;

/// [`HostTexture::ahead`]: no upload was asked for yet; one is on its way
/// here; it has run; one was recorded into a list.
pub(crate) const NONE: u8 = 0;
const PENDING: u8 = 1;
const DONE: u8 = 2;
pub(crate) const LISTED: u8 = 3;

/// Bytes of title memory on their way at most: past it uploads go into the
/// lists, as before.
const MOST: u64 = 96 << 20;
/// Bytes and textures of one submission at most.
const BATCH: (u64, usize) = (16 << 20, 64);
const SECOND: u64 = 1_000_000;
static WAITED_US: AtomicU64 = AtomicU64::new(0);
static TRACKING: AtomicBool = AtomicBool::new(false);
static CONTENDED: AtomicBool = AtomicBool::new(false);
static DEFERRED_BYTES: AtomicU64 = AtomicU64::new(0);
static SPACED_BATCHES: AtomicU64 = AtomicU64::new(0);

fn admit() -> bool {
    crate::asked_for!("VICTORY_AHEAD_ADMIT")
}

fn wait_pct() -> u64 {
    static PCT: OnceLock<u64> = OnceLock::new();
    crate::live_once!("VICTORY_AHEAD_ADMIT_WAIT_PCT", PCT, |live| crate::live::var(&live, "VICTORY_AHEAD_ADMIT_WAIT_PCT").ok()
        .and_then(|v| v.parse::<u64>().ok()).unwrap_or(25).min(100))
}

fn admit_bytes() -> u64 {
    static BYTES: OnceLock<u64> = OnceLock::new();
    crate::live_once!("VICTORY_AHEAD_ADMIT_MB", BYTES, |live| crate::live::var(&live, "VICTORY_AHEAD_ADMIT_MB").ok()
        .and_then(|v| v.parse::<u64>().ok()).unwrap_or(16).saturating_mul(1 << 20))
}

fn gap_us() -> u64 {
    static GAP: OnceLock<u64> = OnceLock::new();
    crate::live_once!("VICTORY_AHEAD_ADMIT_GAP_MS", GAP, |live| crate::live::var(&live, "VICTORY_AHEAD_ADMIT_GAP_MS").ok()
        .and_then(|v| v.parse::<u64>().ok()).unwrap_or(33).saturating_mul(1000))
}

/// Totals over the same window. Dividing both by the frame count gives the
/// per-frame wait and duration without rounding either before the comparison.
fn contended(waited_us: u64, frame_us: u64, pct: u64) -> bool {
    frame_us != 0 && u128::from(waited_us) * 100 > u128::from(frame_us) * u128::from(pct)
}

#[derive(Default)]
struct Contention {
    active: bool,
    quiet_since: Option<u64>,
}

impl Contention {
    fn update(&mut self, now: u64, busy: bool) {
        if busy {
            self.active = true;
            self.quiet_since = None;
        } else if self.active && now - *self.quiet_since.get_or_insert(now) >= 2 * SECOND {
            self.active = false;
        }
    }
}

/// Called under the submission lock. The present samples a separate counter
/// so the card-clock report can still consume its own measurements.
pub(crate) fn submit_waited(us: u64) {
    if TRACKING.load(Relaxed) {
        WAITED_US.fetch_add(us, Relaxed);
    }
}

#[derive(Default)]
struct Samples {
    window: VecDeque<(u64, u64)>,
    contention: Contention,
    mode_us: u64,
    reported: u64,
}

pub(crate) fn presented() {
    let enabled = admit();
    if !enabled && !TRACKING.load(Relaxed) {
        return;
    }
    static SAMPLES: Mutex<Option<Samples>> = Mutex::new(None);
    // Present owns the history. Neither submit nor a COPY worker takes this
    // lock, and a concurrent present may skip a sample.
    let Ok(mut samples) = SAMPLES.try_lock() else { return };
    if !enabled {
        TRACKING.store(false, Relaxed);
        if let Some(samples) = samples.as_mut()
            && !samples.window.is_empty()
        {
            samples.window.clear();
            samples.contention = Contention::default();
            CONTENDED.store(false, Relaxed);
        }
        return;
    }
    let now = crate::host::now_us();
    let waited = WAITED_US.load(Relaxed);
    TRACKING.store(true, Relaxed);
    let samples = samples.get_or_insert_with(Samples::default);
    if let Some(&(last, _)) = samples.window.back()
        && samples.contention.active
    {
        samples.mode_us += now - last;
    }
    samples.window.push_back((now, waited));
    while samples.window.get(1).is_some_and(|&(at, _)| now - at >= SECOND) {
        samples.window.pop_front();
    }
    if let Some(&(start, waited_then)) = samples.window.front() {
        samples.contention.update(now, contended(waited.wrapping_sub(waited_then), now - start, wait_pct()));
    }
    CONTENDED.store(samples.contention.active, Relaxed);
    if now - samples.reported >= 5 * SECOND {
        samples.reported = now;
        tracing::info!(
            active = samples.contention.active,
            contended_ms = samples.mode_us / 1000,
            deferred_bytes = DEFERRED_BYTES.load(Relaxed),
            spaced_batches = SPACED_BATCHES.load(Relaxed),
            "texture COPY admission since the start"
        );
    }
}

fn reservation(in_flight: u64, bytes: u64, limit: u64) -> Option<u64> {
    in_flight.checked_add(bytes).filter(|&total| total <= limit)
}

fn remaining_gap(now: u64, last: Option<u64>, gap: u64) -> u64 {
    last.map_or(0, |last| gap.saturating_sub(now - last))
}

/// Shared only by the two COPY workers, at queue submission itself. A
/// worker's fence wait is outside this lock.
static LAST_SEND: Mutex<Option<u64>> = Mutex::new(None);

/// Whether it is on (`VICTORY_UPLOAD_AHEAD`; off).
pub(crate) fn on() -> bool {
    #[cfg(any(feature = "diagnostics", feature = "ab"))]
    if let Some(on) = crate::ab::pick("VICTORY_UPLOAD_AHEAD") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    crate::live_once!("VICTORY_UPLOAD_AHEAD", ON, |live| crate::live::var_os(&live, "VICTORY_UPLOAD_AHEAD").is_some_and(|v| v != "0"))
}

/// An upload on its way.
pub(crate) struct Job {
    staging: Arc<Staging>,
    copy: Arc<HostTexture>,
    asked: std::time::Instant,
    then: Mutex<Then>,
}

/// Where a job's copy is, and what follows it.
enum Then {
    /// What to do when it has run.
    Waiting(Vec<Box<dyn FnOnce() + Send>>),
    /// It has.
    Ran,
    /// It failed: nothing follows.
    Failed,
}

impl Job {
    /// Calls `f` when the copy has run: now if it has, never if it failed.
    pub(crate) fn then(&self, f: impl FnOnce() + Send + 'static) {
        let mut then = self.then.lock().unwrap_or_else(|e| e.into_inner());
        match &mut *then {
            Then::Waiting(then) => then.push(Box::new(f)),
            Then::Ran => {
                drop(then);
                f();
            }
            Then::Failed => {}
        }
    }
}

/// What a texture asked for here gets.
pub(crate) enum Taken {
    /// A job of its own, to be [`send`] once what follows it is added.
    New(Arc<Job>),
    /// One already on its way, or that has run.
    Known(Arc<Job>),
}

static QUEUE: (Mutex<VecDeque<Arc<Job>>>, Condvar) = (Mutex::new(VecDeque::new()), Condvar::new());
/// Those on their way, by host copy ([`HostTexture::serial`]).
static ON_THEIR_WAY: Way<Arc<Job>> = Way::new();
static BYTES: AtomicU64 = AtomicU64::new(0);
/// Since the start: uploads, bytes, microseconds from the asking until the
/// copy had run, the longest; askings turned down; waits of lists; waits for
/// a claim whose job was still being made, the longest (microseconds); copies
/// that failed.
static STATS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

/// The uploads on their way, by host copy: one a claim has reserved and is
/// making the job of (`None`), or its job. A copy is [`PENDING`] only while it
/// is here: the two change together under the lock, so that who finds it
/// [`PENDING`] finds what to wait for.
struct Way<J> {
    entries: Mutex<Vec<(u64, Option<J>)>>,
    /// An entry got its job, or went.
    moved: Condvar,
    len: AtomicUsize,
}

impl<J: Clone> Way<J> {
    /// How long is waited for one upload at most.
    const PATIENCE: std::time::Duration = std::time::Duration::from_secs(1);

    const fn new() -> Self {
        Way { entries: Mutex::new(Vec::new()), moved: Condvar::new(), len: AtomicUsize::new(0) }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<(u64, Option<J>)>> {
        self.entries.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, way: std::sync::MutexGuard<'a, Vec<(u64, Option<J>)>>) -> std::sync::MutexGuard<'a, Vec<(u64, Option<J>)>> {
        self.moved.wait_timeout(way, std::time::Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0
    }

    /// Reserves the upload of the copy `serial` in `state`, if none was asked
    /// for yet.
    fn reserve<'a>(&'a self, state: &'a AtomicU8, serial: u64) -> Option<Reserved<'a, J>> {
        let mut way = self.lock();
        state.compare_exchange(NONE, PENDING, AcqRel, Acquire).ok()?;
        way.push((serial, None));
        self.len.store(way.len(), Release);
        Some(Reserved { way: self, state, serial })
    }

    /// The job of `serial`, once it is made if it is reserved; `None`: it is
    /// not on its way (any more), or not made in time.
    fn known(&self, serial: u64) -> Option<J> {
        let mut way = self.lock();
        let began = std::time::Instant::now();
        let mut waited = false;
        let job = loop {
            match way.iter().find(|(s, _)| *s == serial) {
                Some((_, None)) if began.elapsed() < Self::PATIENCE => {
                    waited = true;
                    way = self.wait(way);
                }
                Some((_, job)) => break job.clone(),
                None => break None,
            }
        };
        if waited {
            waited_for_a_claim(began);
        }
        job
    }

    /// Waits until `serial` is not on its way (for [`Self::PATIENCE`] at most).
    fn passed(&self, serial: u64) {
        let mut way = self.lock();
        let began = std::time::Instant::now();
        let mut claim = false;
        while let Some((_, job)) = way.iter().find(|(s, _)| *s == serial) {
            let reserved = job.is_none();
            if claim && !reserved {
                waited_for_a_claim(began);
            }
            claim = reserved;
            if began.elapsed() >= Self::PATIENCE {
                break;
            }
            way = self.wait(way);
        }
        if claim {
            waited_for_a_claim(began);
        }
    }

    /// Those `done` says are not on their way any more.
    fn remove(&self, done: impl Fn(u64) -> bool) {
        let mut way = self.lock();
        way.retain(|(serial, _)| !done(*serial));
        self.len.store(way.len(), Release);
        self.moved.notify_all();
    }

    /// Waits until nothing is on its way (two seconds at most): how many were.
    fn drain(&self) -> usize {
        if self.len.load(Acquire) == 0 {
            return 0;
        }
        let mut way = self.lock();
        let waiting = way.len();
        let started = std::time::Instant::now();
        while !way.is_empty() && started.elapsed().as_millis() < 2000 {
            way = self.wait(way);
        }
        waiting
    }
}

fn waited_for_a_claim(began: std::time::Instant) {
    STATS[6].fetch_add(1, Relaxed);
    STATS[7].fetch_max(began.elapsed().as_micros() as u64, Relaxed);
}

/// An upload reserved and not made yet. Dropped, it is given up: the upload
/// is the list's.
struct Reserved<'a, J: Clone> {
    way: &'a Way<J>,
    state: &'a AtomicU8,
    serial: u64,
}

impl<J: Clone> Reserved<'_, J> {
    /// Its job is made.
    fn publish(self, job: J) {
        let mut way = self.way.lock();
        if let Some(entry) = way.iter_mut().find(|(serial, _)| *serial == self.serial) {
            entry.1 = Some(job);
        }
        self.way.moved.notify_all();
        drop(way);
        std::mem::forget(self);
    }
}

impl<J: Clone> Drop for Reserved<'_, J> {
    fn drop(&mut self) {
        let mut way = self.way.lock();
        self.state.store(LISTED, Release);
        way.retain(|(serial, _)| *serial != self.serial);
        self.way.len.store(way.len(), Release);
        self.way.moved.notify_all();
    }
}

/// Takes the first upload of `resource`'s levels from `first` on, `there` of
/// whose bytes are mapped (`u64::MAX`: not known). `None`: the list's.
pub(crate) fn take(resource: This, first: u32, there: u64) -> Option<Taken> {
    if on() { claim(resource, first, there) } else { None }
}

fn claim(resource: This, first: u32, there: u64) -> Option<Taken> {
    workers()?;
    let turned_down = || {
        STATS[4].fetch_add(1, Relaxed);
        None
    };
    let copy = crate::resource::host_copy(resource)?;
    let known = || ON_THEIR_WAY.known(copy.serial).map(Taken::Known);
    if copy.ahead.load(Acquire) == PENDING {
        return known();
    }
    let most = if crate::residency::limited_host_ram() { 32 << 20 } else { MOST };
    if !crate::residency::allow_staging_growth(false)
        || BYTES.load(Relaxed) >= most
        || copy.flags() & 0x7 != 0
        || copy.state.load(Relaxed) != 0
        || copy.grown.load(Relaxed)
        || copy.tiled.is_some()
        || copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some()
        || !crate::pool::fresh(&copy.texture)
        || super::host_wrote(resource as usize)
        || crate::resource::is_aliased(resource)
    {
        return turned_down();
    }
    // Reserved before the staging buffer is made, which can take milliseconds: a list that records
    // an upload meanwhile waits for it. Every return from here on that does not publish the job
    // gives it up.
    let copied = copy.clone();
    let Some(reserved) = ON_THEIR_WAY.reserve(&copied.ahead, copied.serial) else {
        return if copy.ahead.load(Acquire) == PENDING { known() } else { turned_down() };
    };
    super::PICKING.set(Some(there));
    let staging = super::staging(resource, &copy, first);
    super::PICKING.set(None);
    let Some(staging) = staging.filter(|_| !refused_for_test(Refusal::NoStaging)) else {
        return turned_down();
    };
    if staging.on_demand
        || staging.is_gpu()
        || staging.first != staging.level0
        || staging.uploaded.load(Relaxed)
        || !staging.once.load(Relaxed)
        || refused_for_test(Refusal::Staging)
    {
        return turned_down();
    }
    let bytes = staging.read as u64;
    let refuse = refused_for_test(Refusal::Admission);
    let contained = CONTENDED.load(Relaxed) && admit() || refuse;
    if contained {
        let limit = if refuse { 0 } else { most.min(admit_bytes()) };
        if BYTES.fetch_update(Relaxed, Relaxed, |used| reservation(used, bytes, limit)).is_err() {
            DEFERRED_BYTES.fetch_add(bytes, Relaxed);
            return turned_down();
        }
    }
    if super::no_wait() && super::fill_unlocked() {
        staging.expected.store(if there == u64::MAX { super::mapped_bytes(staging.memory, staging.read) } else { there }, Relaxed);
    }
    let job = Arc::new(Job { staging, copy, asked: std::time::Instant::now(), then: Mutex::new(Then::Waiting(Vec::new())) });
    if !contained {
        BYTES.fetch_add(bytes, Relaxed);
    }
    reserved.publish(job.clone());
    Some(Taken::New(job))
}

/// Why a claim is turned down after it reserved the upload.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Refusal {
    NoStaging,
    Staging,
    Admission,
}

#[cfg(not(test))]
fn refused_for_test(_: Refusal) -> bool {
    false
}

#[cfg(test)]
thread_local! {
    static REFUSE: std::cell::Cell<Option<Refusal>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
fn refused_for_test(why: Refusal) -> bool {
    REFUSE.get() == Some(why)
}

/// Sends a job of [`take`] on its way.
pub(crate) fn send(job: &Arc<Job>) {
    QUEUE.0.lock().unwrap_or_else(|e| e.into_inner()).push_back(job.clone());
    QUEUE.1.notify_one();
}

/// Waits until every upload currently on its way here has finished copying
/// and run its completion callbacks (queuing slot flips into `FLIPS`).
/// Returns how many jobs were waited for.
pub(crate) fn drain() -> usize {
    ON_THEIR_WAY.drain()
}

/// A list is about to record an upload into `copy`: one on its way here runs
/// first, and no other is taken after it.
pub(crate) fn listed(copy: &HostTexture) {
    listed_in(&ON_THEIR_WAY, &copy.ahead, copy.serial);
}

fn listed_in<J: Clone>(way: &Way<J>, state: &AtomicU8, serial: u64) {
    if state.compare_exchange(NONE, LISTED, AcqRel, Acquire) != Err(PENDING) {
        return;
    }
    STATS[5].fetch_add(1, Relaxed);
    way.passed(serial);
}

/// The copy queue and its threads, made on first use.
fn workers() -> Option<&'static ID3D12CommandQueue> {
    /// Free-threaded.
    struct Queue(ID3D12CommandQueue);
    // SAFETY: a command queue is free-threaded.
    unsafe impl Send for Queue {}
    // SAFETY: as above.
    unsafe impl Sync for Queue {}
    static WORKERS: OnceLock<Option<Queue>> = OnceLock::new();
    WORKERS
        .get_or_init(|| {
            let host = crate::host::host()?;
            // SAFETY: plain object creation.
            let queue: ID3D12CommandQueue = unsafe {
                host.device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY,
                        ..Default::default()
                    })
                    .ok()?
            };
            for n in 0..2 {
                let worker = Worker::new(&host.device, queue.clone()).ok()?;
                std::thread::Builder::new()
                    .name(format!("uploads ahead {n}"))
                    .spawn(move || {
                        crate::cores::keep_off_the_frames_cores("uploads ahead");
                        worker.work()
                    })
                    .ok()?;
            }
            Some(Queue(queue))
        })
        .as_ref()
        .map(|q| &q.0)
}

struct Worker {
    device: ID3D12Device,
    queue: ID3D12CommandQueue,
    /// The last submission was sent and not seen to finish: the card may
    /// still read the allocator.
    unconfirmed: bool,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    fence: ID3D12Fence,
}

// SAFETY: a worker's objects are its thread's own; the queue is free-threaded.
unsafe impl Send for Worker {}

impl Worker {
    fn new(device: &ID3D12Device, queue: ID3D12CommandQueue) -> windows::core::Result<Worker> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.Close()?;
            let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            Ok(Worker { device: device.clone(), queue, unconfirmed: false, allocator, list, fence })
        }
    }

    fn work(mut self) {
        let mut value = 0;
        loop {
            let mut jobs = Vec::new();
            {
                let mut queue = QUEUE.0.lock().unwrap_or_else(|e| e.into_inner());
                while queue.is_empty() {
                    queue = QUEUE.1.wait(queue).unwrap_or_else(|e| e.into_inner());
                }
                let mut bytes = 0;
                while bytes < BATCH.0 && jobs.len() < BATCH.1
                    && let Some(job) = queue.pop_front()
                {
                    bytes += job.staging.read as u64;
                    jobs.push(job);
                }
            }
            value += 1;
            let ran = self.copy(&jobs, value);
            if let Err(e) = &ran {
                tracing::warn!(error = %e, jobs = jobs.len(), "uploads ahead did not run: the lists upload these textures");
                if self.unconfirmed {
                    // (What the card may still read stays a while.)
                    crate::host::retire(jobs.clone());
                }
            }
            finish(jobs, ran.is_ok());
        }
    }

    fn copy(&mut self, jobs: &[Arc<Job>], value: u64) -> windows::core::Result<()> {
        for job in jobs {
            job.staging.refresh();
        }
        if self.unconfirmed {
            // SAFETY: plain object creation.
            let fresh = unsafe { self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)? };
            crate::host::retire(std::mem::replace(&mut self.allocator, fresh));
            self.unconfirmed = false;
        }
        // SAFETY: this worker's allocator and list, whose last submission has
        // run (or whose allocator was replaced above); the jobs hold what the list names until after the wait.
        unsafe {
            self.allocator.Reset()?;
            self.list.Reset(&self.allocator, None)?;
            for job in jobs {
                job.record(&self.list);
            }
            self.list.Close()?;
            let lists = [Some(self.list.cast()?)];
            let mut last = admit().then(|| LAST_SEND.lock().unwrap_or_else(|e| e.into_inner()));
            if let Some(last) = last.as_deref()
                && CONTENDED.load(Relaxed)
            {
                let gap = remaining_gap(crate::host::now_us(), *last, gap_us());
                if gap != 0 {
                    SPACED_BATCHES.fetch_add(1, Relaxed);
                    let began = crate::host::now_us();
                    while admit() && CONTENDED.load(Relaxed) {
                        let left = gap.saturating_sub(crate::host::now_us() - began);
                        if left == 0 {
                            break;
                        }
                        std::thread::sleep(std::time::Duration::from_micros(left.min(33_000)));
                    }
                }
            }
            crate::host::before_send(&self.queue);
            self.unconfirmed = true;
            self.queue.ExecuteCommandLists(&lists);
            if let Some(last) = last.as_deref_mut() {
                *last = Some(crate::host::now_us());
            }
            drop(last);
            self.queue.Signal(&self.fence, value)?;
            // (Without an event: this waits.)
            self.fence.SetEventOnCompletion(value, windows::Win32::Foundation::HANDLE::default())?;
            self.unconfirmed = false;
        }
        Ok(())
    }
}

impl Job {
    /// # Safety
    /// `list` is an open copy list, and the job lives until it has run.
    unsafe fn record(&self, list: &ID3D12GraphicsCommandList) {
        let (s, texture) = (&self.staging, &self.copy.texture);
        for (i, footprint) in s.footprints.iter().enumerate() {
            let to = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(texture) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: s.first - s.level0 + i as u32 },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(&s.buffer) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: s.base + footprint.Offset, ..*footprint },
                },
            };
            // SAFETY: the caller's.
            unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, None) };
        }
    }
}

/// The jobs' copies have run, or not (`ok`): then the textures are the lists'
/// to upload, and nothing that waited for them is shown.
fn finish(jobs: Vec<Arc<Job>>, ok: bool) {
    for job in &jobs {
        if ok {
            job.staging.uploaded.store(true, Relaxed);
            job.staging.dirty.store(false, Relaxed);
            job.staging.note_held();
            job.copy.ahead.store(DONE, Release);
        } else {
            job.copy.ahead.store(LISTED, Release);
            STATS[8].fetch_add(1, Relaxed);
        }
        BYTES.fetch_sub(job.staging.read as u64, Relaxed);
    }
    for job in &jobs {
        if !ok {
            let then = std::mem::replace(&mut *job.then.lock().unwrap_or_else(|e| e.into_inner()), Then::Failed);
            drop(then);
            // The slots that waited are due again at the next texture pass.
            crate::descriptor::host::read_short(job.staging.memory as u64);
            continue;
        }
        let us = job.asked.elapsed().as_micros() as u64;
        let n = STATS[0].fetch_add(1, Relaxed) + 1;
        let bytes = STATS[1].fetch_add(job.staging.read as u64, Relaxed) + job.staging.read as u64;
        let all = STATS[2].fetch_add(us, Relaxed) + us;
        let most = STATS[3].fetch_max(us, Relaxed).max(us);
        if n == 1 || n.is_multiple_of(5000) {
            tracing::info!(
                "textures uploaded ahead of the lists (VICTORY_UPLOAD_AHEAD=1), since the start: {n}, {} MB, {:.1} ms from the asking until they were there, the longest {:.0}; {} turned down, {} waited for by lists, {} waits for one still being claimed (the longest {:.1} ms), {} failed and left to the lists",
                bytes >> 20,
                all as f64 / n as f64 / 1e3,
                most as f64 / 1e3,
                STATS[4].load(Relaxed),
                STATS[5].load(Relaxed),
                STATS[6].load(Relaxed),
                STATS[7].load(Relaxed) as f64 / 1e3,
                STATS[8].load(Relaxed)
            );
        }
        let then = std::mem::replace(&mut *job.then.lock().unwrap_or_else(|e| e.into_inner()), Then::Ran);
        if let Then::Waiting(then) = then {
            for f in then {
                f();
            }
        }
    }
    // Remove from `ON_THEIR_WAY` only after `job.then` callbacks have queued
    // their `FLIPS` entries so `drain()` observes every flip ready to apply.
    ON_THEIR_WAY.remove(|serial| jobs.iter().any(|job| job.copy.serial == serial));
    crate::descriptor::host::flip_now();
}

/// Whether `resource`'s host copy was filled here: no list still brings what
/// it shows.
pub(crate) fn there(resource: This) -> bool {
    crate::resource::made_copy(resource).is_some_and(|copy| copy.ahead.load(Acquire) == DONE)
}

/// The state of [`HostTexture::ahead`] of a new host copy.
pub(crate) fn fresh() -> AtomicU8 {
    AtomicU8::new(NONE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_quiet_card_admits_everything() {
        assert!(!contended(24, 100, 25));
        assert!(!contended(25, 100, 25));
        assert!(!contended(u64::MAX, 0, 25));
    }

    #[test]
    fn a_waiting_submitter_holds_uploads_back() {
        assert!(contended(26, 100, 25));
        assert!(contended(u64::MAX, u64::MAX, 25));
        assert!(!contended(u64::MAX, u64::MAX, 100));
    }

    #[test]
    fn contention_needs_two_quiet_seconds_to_clear() {
        let mut state = Contention::default();
        state.update(0, true);
        assert!(state.active);
        state.update(SECOND, false);
        state.update(2 * SECOND, true);
        state.update(3 * SECOND, false);
        state.update(5 * SECOND - 1, false);
        assert!(state.active);
        state.update(5 * SECOND, false);
        assert!(!state.active);
    }

    #[test]
    fn the_contended_queue_admits_only_what_fits() {
        let limit = 16 << 20;
        assert_eq!(reservation(limit - 1, 1, limit), Some(limit));
        assert_eq!(reservation(limit, 1, limit), None);
        assert_eq!(reservation(limit, 1, MOST), Some(limit + 1));
        assert_eq!(reservation(MOST, 1, MOST), None);
        assert_eq!(reservation(u64::MAX, 1, u64::MAX), None);
    }

    #[test]
    fn two_copy_workers_share_the_same_gap() {
        let gap = 33_000;
        assert_eq!(remaining_gap(100, None, gap), 0);
        assert_eq!(remaining_gap(100, Some(100), gap), gap);
        assert_eq!(remaining_gap(33_099, Some(100), gap), 1);
        assert_eq!(remaining_gap(33_100, Some(100), gap), 0);
    }

    /// The texels of a placed texture arrive by the copy queue, all levels of
    /// them, and what waits for them is called then; a second asking finds the
    /// first on its way, and a later one is the list's.
    #[test]
    fn a_placed_texture_is_filled_ahead_of_the_lists() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(host) = crate::host::host() else { return };
        // 256x256 BC7, nine levels.
        let desc = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { (0..whole).for_each(|i| at.add(i).write((i * 13 + i / 509) as u8)) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        assert!(!there(texture));
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let (told, heard) = std::sync::mpsc::channel();
        let also = told.clone();
        let Some(Taken::Known(same)) = claim(texture, 0, u64::MAX) else { panic!("not known") };
        assert!(Arc::ptr_eq(&job, &same));
        job.then(move || told.send(1).unwrap());
        same.then(move || also.send(2).unwrap());
        send(&job);
        let wait = std::time::Duration::from_secs(20);
        assert_eq!((heard.recv_timeout(wait), heard.recv_timeout(wait)), (Ok(1), Ok(2)));
        assert!(there(texture) && claim(texture, 0, u64::MAX).is_none());
        // Level 0 as the card has it, and as the layout says.
        let layout = crate::resource::texture_memory(texture)
            .and_then(|(_, d)| crate::resource::texture_layout(&d).map(|t| t.planes[0].layout.clone()))
            .unwrap();
        let (pitch, rows) = (1024usize, 64usize);
        let mut expected = vec![0u8; pitch * rows];
        // SAFETY: the memory above.
        let tiled = unsafe { std::slice::from_raw_parts(at, whole) };
        layout.detile(tiled, 0, 0, &mut expected, pitch, pitch * rows).unwrap();
        let back = host.read_back_buffer((pitch * rows) as u64).unwrap();
        let list = host.new_list().unwrap();
        list.close();
        list.reset();
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: 0,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(98),
                Width: 256,
                Height: 256,
                Depth: 1,
                RowPitch: pitch as u32,
            },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&back) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(&copy.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        // SAFETY: an open list, live resources; the mapping spans the buffer.
        unsafe {
            list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            list.close();
            host.execute(&[&list]);
            let mut data = std::ptr::null_mut();
            back.Map(0, None, Some(&mut data)).unwrap();
            let seen = std::slice::from_raw_parts(data.cast::<u8>(), pitch * rows);
            assert!(seen == expected.as_slice(), "level 0's blocks");
            back.Unmap(0, None);
        }
    }

    #[test]
    fn drain_waits_until_then_callbacks_have_run() {
        use std::sync::atomic::AtomicBool;
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        let Some(_host) = crate::host::host() else { return };
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays for the test.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(at, 0x5a, whole) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        if !crate::pool::fresh(&copy.texture) {
            return;
        }
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        let ran = Arc::new(AtomicBool::new(false));
        let flag = ran.clone();
        job.then(move || flag.store(true, std::sync::atomic::Ordering::Release));
        send(&job);
        assert!(drain() >= 1);
        assert!(ran.load(std::sync::atomic::Ordering::Acquire), "job.then callback must run before drain() returns");
        assert_eq!(drain(), 0);
    }

    type TestWay = Way<u32>;

    /// The reservation and the state change together: while the lock is held
    /// elsewhere neither shows.
    #[test]
    fn a_reservation_is_made_with_the_state_change() {
        let way = TestWay::new();
        let state = AtomicU8::new(NONE);
        let held = way.lock();
        std::thread::scope(|scope| {
            let claim = scope.spawn(|| way.reserve(&state, 7).map(|r| r.publish(1)).is_some());
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert_eq!(state.load(Acquire), NONE, "pending with nothing to wait for");
            assert!(held.is_empty());
            drop(held);
            assert!(claim.join().unwrap());
        });
        assert_eq!(state.load(Acquire), PENDING);
        assert_eq!(way.known(7), Some(1));
    }

    /// A list that records an upload while a claim makes its job waits until
    /// the job is made and has run, or the claim is given up; so does a
    /// second claim until there is a job.
    #[test]
    fn lists_and_claims_wait_for_a_reservation() {
        let soon = std::time::Duration::from_millis(120);
        for given_up in [false, true] {
            let way = TestWay::new();
            let state = AtomicU8::new(NONE);
            let reserved = way.reserve(&state, 7).unwrap();
            assert!(way.reserve(&state, 7).is_none());
            assert_eq!(way.len.load(Acquire), 1, "drain sees it");
            let began = std::time::Instant::now();
            std::thread::scope(|scope| {
                let list = scope.spawn(|| {
                    listed_in(&way, &state, 7);
                    (state.load(Acquire), began.elapsed())
                });
                let claim = scope.spawn(|| (way.known(7), began.elapsed()));
                std::thread::sleep(soon);
                assert!(!list.is_finished() && !claim.is_finished());
                if given_up {
                    drop(reserved);
                    assert_eq!(claim.join().unwrap().0, None);
                } else {
                    reserved.publish(3);
                    assert_eq!(claim.join().unwrap().0, Some(3));
                    std::thread::sleep(soon);
                    assert!(!list.is_finished(), "its copy has not run");
                    state.store(DONE, Release);
                    way.remove(|serial| serial == 7);
                }
                let (seen, took) = list.join().unwrap();
                assert_eq!(seen, if given_up { LISTED } else { DONE });
                assert!(took >= soon && took < TestWay::PATIENCE, "{took:?}");
            });
            assert_eq!(way.drain(), 0);
        }
    }

    /// A wait for a claim that is never done ends, and is counted.
    #[test]
    fn a_wait_for_a_claim_ends_after_a_second() {
        let way = TestWay::new();
        let state = AtomicU8::new(NONE);
        let reserved = way.reserve(&state, 7).unwrap();
        let counted = STATS[6].load(Relaxed);
        let began = std::time::Instant::now();
        listed_in(&way, &state, 7);
        assert!(began.elapsed() >= TestWay::PATIENCE && began.elapsed() < 3 * TestWay::PATIENCE);
        assert!(STATS[6].load(Relaxed) > counted && STATS[7].load(Relaxed) >= 1_000_000);
        drop(reserved);
        assert_eq!(way.drain(), 0);
    }

    /// The published job stays on its way after the claim returns, and the
    /// state stays pending; a claim that unwinds gives up.
    #[test]
    fn a_published_reservation_is_not_given_up() {
        let way = TestWay::new();
        let state = AtomicU8::new(NONE);
        way.reserve(&state, 7).unwrap().publish(9);
        assert_eq!((state.load(Acquire), way.known(7), way.len.load(Acquire)), (PENDING, Some(9), 1));
        let other = AtomicU8::new(NONE);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _reserved = way.reserve(&other, 8).unwrap();
            panic!("making the staging buffer");
        }));
        assert!(unwound.is_err());
        assert_eq!((other.load(Acquire), way.known(8), way.len.load(Acquire)), (LISTED, None, 1));
    }

    /// A placed BC7 texture of 128x128, its host copy; `None`: no host.
    fn placed_texture() -> Option<(This, Arc<HostTexture>)> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        crate::host::host()?;
        let desc = [3u32, 0, 0, 0, 128, 0, 128, 0x8_0001, 98, 1, 0, 0x105, 0, 0];
        let whole = crate::resource::placed_bytes(&desc).unwrap() as usize;
        // SAFETY: memory of our own that stays for the test.
        let at = unsafe { VirtualAlloc(std::ptr::null(), whole, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
        // SAFETY: as above.
        unsafe { std::ptr::write_bytes(at, 0x5a, whole) };
        let texture = crate::resource::texture_at(at as u64, &desc).unwrap();
        crate::resource::want_level(texture, 0);
        let copy = crate::resource::host_copy(texture).unwrap();
        crate::pool::fresh(&copy.texture).then_some((texture, copy))
    }

    /// Every way a claim is turned down after it reserved the upload leaves
    /// nothing on its way, and the upload to the lists.
    #[test]
    fn a_claim_turned_down_gives_its_reservation_up() {
        for why in [Refusal::NoStaging, Refusal::Staging, Refusal::Admission] {
            let Some((texture, copy)) = placed_texture() else { return };
            REFUSE.set(Some(why));
            let taken = claim(texture, 0, u64::MAX);
            REFUSE.set(None);
            assert!(taken.is_none(), "{why:?}");
            assert_eq!(copy.ahead.load(Acquire), LISTED, "{why:?}");
            assert!(ON_THEIR_WAY.known(copy.serial).is_none(), "{why:?}");
            let began = std::time::Instant::now();
            listed(&copy);
            assert!(began.elapsed() < Way::<u32>::PATIENCE / 2, "{why:?}: a list waited");
        }
    }

    /// A copy that failed is the list's: nothing that waited for it runs, then
    /// or later, the staging buffer still has its upload to make, the bytes
    /// are given back, and nothing is on its way.
    #[test]
    fn a_failed_copy_is_left_to_the_lists() {
        let Some((texture, copy)) = placed_texture() else { return };
        let Some(Taken::New(job)) = claim(texture, 0, u64::MAX) else { panic!("not taken") };
        job.staging.refresh();
        let ran = Arc::new(AtomicUsize::new(0));
        let counts = || {
            let ran = ran.clone();
            move || {
                ran.fetch_add(1, AcqRel);
            }
        };
        job.then(counts());
        let failed = STATS[8].load(Relaxed);
        finish(vec![job.clone()], false);
        job.then(counts());
        assert_eq!(ran.load(Acquire), 0, "shown without its bytes");
        assert_eq!(copy.ahead.load(Acquire), LISTED);
        assert!(!there(texture) && !job.staging.uploaded.load(Relaxed) && job.staging.dirty.load(Relaxed));
        assert!(copy.holds.lock().unwrap().is_none());
        assert_eq!(STATS[8].load(Relaxed), failed + 1);
        assert!(ON_THEIR_WAY.known(copy.serial).is_none());
        // (The other tests' uploads end too.)
        let began = std::time::Instant::now();
        while BYTES.load(Relaxed) != 0 && began.elapsed().as_secs() < 10 {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(BYTES.load(Relaxed), 0, "the bytes were not given back (once)");
        let began = std::time::Instant::now();
        while drain() != 0 && began.elapsed().as_secs() < 10 {}
        assert_eq!(drain(), 0);
    }

    /// The allocator of a submission that was sent and not seen to finish is
    /// not reset: the next copy has another, and one that was seen to keeps it.
    #[test]
    fn an_allocator_the_card_may_read_is_replaced() {
        let Some(host) = crate::host::host() else { return };
        // SAFETY: plain object creation.
        let queue: ID3D12CommandQueue = unsafe {
            host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() }).unwrap()
        };
        let mut worker = Worker::new(&host.device, queue).unwrap();
        let first = worker.allocator.clone();
        worker.copy(&[], 1).unwrap();
        assert!(!worker.unconfirmed && worker.allocator == first);
        worker.unconfirmed = true;
        worker.copy(&[], 2).unwrap();
        assert!(!worker.unconfirmed && worker.allocator != first);
    }
}
