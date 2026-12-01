//! Bounded staging for large sends to copies in the card's memory
//! (`VICTORY_BOUNDED_BULK=1`, read once at launch; off by default).
//!
//! At world load one submission sends 1.7 to 2 GB of title bytes to copies
//! in the card's memory. [`send::take`] takes them into one upload buffer of
//! that size, made for it and let go once the submission has run: for that
//! while the PC's memory holds the title's bytes twice, and the commit and
//! working set of the process jump by the same amount at the moment free
//! memory is lowest.
//!
//! With this switch the long runs of eligible copies go up through a few
//! upload slots of [`SLOT_BYTES`] instead: the submitting thread fills a slot
//! from the CPU sides, sends a list that copies it to the card sides, and
//! takes the next slot that the card has finished with, waiting for one if
//! none is free. Everything is taken while the submission is prepared, as
//! [`send`] does (the bytes are those of this submission, whatever later
//! submissions write), and every list goes to the drawing queue at the place
//! the submission's own list of sends would have, ahead of it: the copy's
//! hashes in that list are made from what was streamed. What is not eligible
//! (short runs that go as pairs, copies shaders may write, mapped or placed
//! copies) still goes through [`send::take`].
//!
//! Each `ExecuteCommandLists` boundary lets the destination buffers decay to
//! the common state, from which the copy and the reads of the hash pass
//! promote them.
//!
//! A RAM switch: what it saves is judged from separate launches (`AGENTS.md`,
//! "One build, many settings"), so it is read at launch only.

use super::*;
use crate::shadow::Shadow;

/// Slots made at most before waiting for one (more only when a wait runs
/// past [`WAIT_MS`]).
const SLOTS: usize = 3;
/// Bytes of one slot.
const SLOT_BYTES: usize = 32 << 20;
/// A send streams only when its eligible long runs come to at least this.
const MIN_BYTES: u64 = 128 << 20;
/// Runs shorter than this keep a copy's sends on the ordinary path.
const MIN_RUN: usize = 4 << 10;
/// Bounds on the command preparation (otherwise the ordinary path).
const MAX_REGIONS: usize = 1 << 18;
const MAX_BATCHES: usize = 4096;
/// A wait for a slot longer than this makes another slot instead: the card
/// may be held behind work that waits for something this thread does later.
const WAIT_MS: u32 = 2000;
/// An idle ring is let go after this.
const IDLE_MS: u128 = 3000;

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(super) static FORCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether large sends go through bounded slots (`VICTORY_BOUNDED_BULK=1`).
pub(super) fn on() -> bool {
    #[cfg(test)]
    if FORCE.load(Ordering::Relaxed) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_BOUNDED_BULK").is_some_and(|v| v == "1");
        if on {
            tracing::info!(
                slots = SLOTS,
                slot_mib = SLOT_BYTES >> 20,
                min_mib = MIN_BYTES >> 20,
                "large sends to copies in the card's memory go through bounded slots (VICTORY_BOUNDED_BULK)"
            );
        }
        on
    })
}

/// One piece of a slot: `len` bytes of dirty copy `copy` at `offset`, at
/// `slot_offset` of the batch's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Region {
    pub(super) copy: usize,
    pub(super) offset: usize,
    pub(super) slot_offset: usize,
    pub(super) len: usize,
}

/// Which dirty copies stream, and their pieces by slot.
#[derive(Debug, Default)]
pub(super) struct Layout {
    pub(super) streamed: Vec<bool>,
    pub(super) batches: Vec<Vec<Region>>,
    pub(super) bytes: u64,
}

/// Lays out the ranges of the copies `eligible` allows into slots of
/// `slot_bytes`, in order: copy by copy, range by range, each slot filled
/// before the next. `None` if they come to less than `minimum` bytes or
/// past the preparation bounds.
pub(super) fn plan(eligible: &[bool], ranges: &[&[(usize, usize)]], minimum: u64, slot_bytes: usize) -> Option<Layout> {
    debug_assert_eq!(eligible.len(), ranges.len());
    // Keep ordinary submits out of the allocations below.
    let mut total = 0u64;
    'count: for (ok, rs) in eligible.iter().zip(ranges) {
        if !ok {
            continue;
        }
        for &(a, b) in rs.iter() {
            total += (b - a) as u64;
            if total >= minimum {
                break 'count;
            }
        }
    }
    if total < minimum || slot_bytes == 0 {
        return None;
    }
    let mut layout = Layout { streamed: eligible.to_vec(), batches: Vec::new(), bytes: 0 };
    let mut regions = 0usize;
    let mut slot_offset = 0usize;
    for (copy, (ok, rs)) in eligible.iter().zip(ranges).enumerate() {
        if !ok {
            continue;
        }
        for &(from, to) in rs.iter() {
            layout.bytes += (to - from) as u64;
            let mut offset = from;
            while offset < to {
                if slot_offset == 0 {
                    if layout.batches.len() == MAX_BATCHES {
                        return None;
                    }
                    layout.batches.push(Vec::new());
                }
                regions += 1;
                if regions > MAX_REGIONS {
                    return None;
                }
                let len = (to - offset).min(slot_bytes - slot_offset);
                layout.batches.last_mut()?.push(Region { copy, offset, slot_offset, len });
                offset += len;
                slot_offset = (slot_offset + len) % slot_bytes;
            }
        }
    }
    Some(layout)
}

/// Whether a dirty copy's sends may stream: every range a long run inside
/// the copy, no shader write or look pending or declared on it (a relay
/// fetch beside the sends reads declared copies), not title memory in
/// place, and its card side a buffer of the card's own heap.
fn eligible(shadow: &Shadow, ranges: &[(usize, usize)], excluded: &[usize]) -> bool {
    let ok = !ranges.is_empty()
        && shadow.card_sides().is_some()
        && !shadow.card_data().is_null()
        && ranges.iter().all(|&(a, b)| b >= a + MIN_RUN && b as u64 <= shadow.span().1)
        && !shadow.writes_pending()
        && !shadow.written()
        && !shadow.stores_kept()
        && !shadow.in_place()
        && !excluded.contains(&(shadow.buffer.as_raw() as usize));
    if !ok {
        return false;
    }
    let mut heap = D3D12_HEAP_PROPERTIES::default();
    // SAFETY: the shadow owns a live resource.
    unsafe { shadow.buffer.GetHeapProperties(Some(&mut heap), None) }.is_ok() && heap.Type == D3D12_HEAP_TYPE_DEFAULT
}

/// Of slots that hold work up to `until` (fence values), with the card done
/// up to `completed`: one that is free, else the one done soonest. `None`
/// when there are none.
pub(super) fn pick(until: &[u64], completed: u64) -> Option<(usize, bool)> {
    if let Some(i) = until.iter().position(|&u| fence_reached(completed, u)) {
        return Some((i, true));
    }
    until.iter().enumerate().min_by_key(|&(_, &u)| u).map(|(i, _)| (i, false))
}

struct Slot {
    buffer: ID3D12Resource,
    data: usize,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    /// The ring's fence value after which the card is done with it.
    until: u64,
}

struct Ring {
    slots: Vec<Slot>,
    fence: ID3D12Fence,
    event: HANDLE,
    sent: u64,
    last_used: std::time::Instant,
}

// SAFETY: D3D12 objects (free-threaded), a mapping and an event, used under
// RING's lock only.
unsafe impl Send for Ring {}

impl Drop for Ring {
    fn drop(&mut self) {
        // SAFETY: the ring's own event. Rings are dropped only once their
        // last copy has run ([`trim`]) or with no copy sent.
        let _ = unsafe { windows::Win32::Foundation::CloseHandle(self.event) };
    }
}

static RING: Mutex<Option<Ring>> = Mutex::new(None);

/// Since the start: bounded sends, bytes streamed, batches, waits for a slot,
/// microseconds waited, slots made past [`SLOTS`], most slot bytes at once.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

impl Ring {
    fn new(host: &Host) -> Option<Self> {
        // SAFETY: plain creation of a private fence and event.
        unsafe {
            let fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(Self { slots: Vec::new(), fence, event, sent: 0, last_used: std::time::Instant::now() })
        }
    }

    fn completed(&self) -> u64 {
        // SAFETY: the ring owns the fence.
        let completed = unsafe { self.fence.GetCompletedValue() };
        if completed == u64::MAX {
            fail(format_args!("device removed while sending through bounded slots"));
        }
        completed
    }

    fn make_slot(host: &Host) -> Option<Slot> {
        let (buffer, data) = host.upload_buffer_own(SLOT_BYTES as u64)?;
        name(&buffer, || "bounded send slot (VICTORY_BOUNDED_BULK)".into());
        // SAFETY: a new allocator and a list on it, closed until used.
        unsafe {
            let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
            let list: ID3D12GraphicsCommandList =
                host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
            list.Close().ok()?;
            Some(Slot { buffer, data: data as usize, allocator, list, until: 0 })
        }
    }

    /// A slot the card is done with: a free one, a new one while fewer than
    /// [`SLOTS`], else the one done soonest once it is (another if that
    /// takes past [`WAIT_MS`]).
    fn take_slot(&mut self, host: &Host) -> Option<usize> {
        let until: Vec<u64> = self.slots.iter().map(|s| s.until).collect();
        let completed = self.completed();
        match pick(&until, completed) {
            Some((i, true)) => return Some(i),
            _ if self.slots.len() < SLOTS => {
                self.slots.push(Self::make_slot(host)?);
                return Some(self.slots.len() - 1);
            }
            _ => {}
        }
        let (i, _) = pick(&until, completed)?;
        let target = self.slots[i].until;
        let began = std::time::Instant::now();
        let _waiting = crate::timeline::span("bounded sends: waiting for a slot");
        let was_working = working(false);
        // SAFETY: the ring's fence and event, used under RING's lock.
        let status = unsafe {
            if let Err(e) = self.fence.SetEventOnCompletion(target, self.event) {
                fail(format_args!("bounded send slot: SetEventOnCompletion({target}) failed: {e}"));
            }
            WaitForSingleObject(self.event, WAIT_MS)
        };
        stood(began);
        working(was_working);
        STATS[3].fetch_add(1, Ordering::Relaxed);
        STATS[4].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        if fence_reached(self.completed(), target) {
            return Some(i);
        }
        if status != WAIT_OBJECT_0 {
            // Not done yet: rather than stand on a card that may wait for us,
            // one slot more (let go with the ring).
            if let Some(slot) = Self::make_slot(host) {
                STATS[5].fetch_add(1, Ordering::Relaxed);
                tracing::warn!(slots = self.slots.len() + 1, "a bounded send slot was not free in time; one more is made");
                self.slots.push(slot);
                return Some(self.slots.len() - 1);
            }
        }
        // SAFETY: as above; nothing else to do but wait.
        unsafe { wait_host_fence(&self.fence, target, self.event, "bounded send slot") };
        Some(i)
    }
}

/// Lets the ring go once it has been idle a while and its copies have run
/// (every sweep, [`send::tick`]'s).
pub(super) fn trim() {
    let Ok(mut ring) = RING.try_lock() else {
        return;
    };
    let idle = ring
        .as_ref()
        .is_some_and(|r| r.last_used.elapsed().as_millis() >= IDLE_MS && fence_reached(r.completed(), r.sent));
    if idle {
        *ring = None;
    }
}

/// Streams the long runs of `dirty`'s eligible copies through the slots, if
/// they come to at least [`MIN_BYTES`]; which copies were streamed. The
/// caller holds the order of the queue and has not yet sent the
/// submission's own list of sends. `excluded`: the card buffers of copies
/// declared or looked at by this submission.
pub(super) fn stream(host: &Host, dirty: &[(std::sync::Arc<Shadow>, crate::shadow::DirtyRanges)], excluded: &[usize]) -> Option<Vec<bool>> {
    // Cheap first: the eligible bytes, before any heap or set is asked for.
    let mut total = 0u64;
    for (_, ranges) in dirty {
        for &(a, b) in ranges.iter() {
            if b >= a + MIN_RUN {
                total += (b - a) as u64;
            }
        }
        if total >= MIN_BYTES {
            break;
        }
    }
    if total < MIN_BYTES {
        return None;
    }
    let began = std::time::Instant::now();
    let mut seen: Vec<usize> = Vec::with_capacity(dirty.len());
    let ok: Vec<bool> = dirty
        .iter()
        .map(|(shadow, ranges)| {
            // A second view of the same buffer keeps the ordinary path.
            let raw = shadow.buffer.as_raw() as usize;
            let first = !seen.contains(&raw);
            seen.push(raw);
            first && eligible(shadow, ranges, excluded)
        })
        .collect();
    let ranges: Vec<&[(usize, usize)]> = dirty.iter().map(|(_, r)| r.as_slice()).collect();
    let layout = plan(&ok, &ranges, MIN_BYTES, SLOT_BYTES)?;
    let mut guard = RING.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        *guard = Ring::new(host);
    }
    let ring = guard.as_mut()?;
    // The sends wait, on the card, for what was asked to be resident, as
    // the submission's own list does.
    before_send(&host.queue);
    let mut stalls_before = STATS[3].load(Ordering::Relaxed);
    let stall_us_before = STATS[4].load(Ordering::Relaxed);
    let mut pieces = Vec::new();
    let mut tasks = Vec::new();
    let mut moves = Vec::new();
    for (n, batch) in layout.batches.iter().enumerate() {
        let Some(index) = ring.take_slot(host) else {
            if n == 0 {
                // Nothing sent yet: the ordinary path takes it all.
                return None;
            }
            fail(format_args!("no bounded send slot after {n} batches were sent"));
        };
        let slot = &ring.slots[index];
        moves.clear();
        moves.extend(batch.iter().map(|r| {
            (dirty[r.copy].0.card_data() as usize + r.offset, slot.data + r.slot_offset, r.len)
        }));
        send::pack_copy_tasks_into(&moves, &mut pieces, &mut tasks);
        let fill = |task: usize| {
            let (lo, hi) = tasks[task];
            for &(from, to, len) in &pieces[lo..hi] {
                // SAFETY: inside the copy's CPU side (written only by the
                // thread that prepares, which is this one, and the landing,
                // which eligibility kept away) and inside the slot, which the
                // card is done with; tasks write disjoint pieces of it.
                unsafe { std::ptr::copy_nonoverlapping(from as *const u8, to as *mut u8, len) };
            }
        };
        if tasks.len() > 1 {
            crate::land::each_under(tasks.len(), &fill);
        } else if tasks.len() == 1 {
            fill(0);
        }
        // Write-combined stores out before the card may read them.
        std::sync::atomic::fence(Ordering::SeqCst);
        let target = ring.sent + 1;
        // SAFETY: the slot's allocator and list are the card's no more
        // (its fence value was reached or it is new); live buffers, and each
        // region lies inside its copy (eligibility) and its slot (`plan`).
        let recorded = unsafe {
            (|| -> windows::core::Result<()> {
                slot.allocator.Reset()?;
                slot.list.Reset(&slot.allocator, None)?;
                for r in batch {
                    slot.list.CopyBufferRegion(&dirty[r.copy].0.buffer, r.offset as u64, &slot.buffer, r.slot_offset as u64, r.len as u64);
                }
                slot.list.Close()?;
                host.queue.ExecuteCommandLists(&[Some(slot.list.cast()?)]);
                host.queue.Signal(&ring.fence, target)
            })()
        };
        if let Err(e) = recorded {
            // Some may be on the queue: going on, or back to the ordinary
            // path, could send bytes at the wrong place.
            fail(format_args!("a bounded send could not be sent ({e})"));
        }
        ring.sent = target;
        ring.slots[index].until = target;
        host.card_sent();
    }
    ring.last_used = std::time::Instant::now();
    let slot_bytes = (ring.slots.len() * SLOT_BYTES) as u64;
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(layout.bytes, Ordering::Relaxed);
    STATS[2].fetch_add(layout.batches.len() as u64, Ordering::Relaxed);
    STATS[6].fetch_max(slot_bytes, Ordering::Relaxed);
    stalls_before = STATS[3].load(Ordering::Relaxed) - stalls_before;
    tracing::info!(
        streamed_mib = layout.bytes >> 20,
        copies = layout.streamed.iter().filter(|&&s| s).count(),
        batches = layout.batches.len(),
        slot_mib = slot_bytes >> 20,
        waits = stalls_before,
        wait_ms = (STATS[4].load(Ordering::Relaxed) - stall_us_before) / 1000,
        ms = began.elapsed().as_millis() as u64,
        "bounded send (VICTORY_BOUNDED_BULK)"
    );
    Some(layout.streamed)
}

/// What the ring holds now, in bytes (tests).
#[cfg(test)]
pub(super) fn ring_bytes() -> u64 {
    RING.lock().unwrap().as_ref().map_or(0, |r| (r.slots.len() * SLOT_BYTES) as u64)
}
