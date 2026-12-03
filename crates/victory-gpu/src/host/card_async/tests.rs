//! `VICTORY_CARD_COPY_ASYNC` on a real card: the oracle (card sides and hashes byte for byte the
//! same as the submitting thread's own sends, with the title writing the CPU sides as soon as
//! it may), the mutants it catches, and the game-shaped bench of the submitting thread's time.
//!
//! Run alone, one at a time (they share the card's compare work and the engine):
//! `victory_gpu-*.exe --ignored --test-threads=1 host::card_async::tests`.

use super::*;

const PIECE: usize = 64 << 10;

/// A small deterministic generator.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// Copies in the card's memory with their CPU sides (plain memory, as the private mirrors).
struct Set {
    shadows: Vec<Arc<Shadow>>,
    cpu: Vec<&'static mut [u8]>,
}

fn host_ready() -> &'static Host {
    let host = host().expect("a real D3D12 host is required");
    let began = std::time::Instant::now();
    while !host.card_ready() {
        assert!(began.elapsed().as_secs() < 60, "the card's compare was not made");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert!(send::own() && send::ready(host), "submission-owned sends must be available");
    host
}

fn make_set(host: &Host, sizes: &[usize]) -> Set {
    let mut shadows = Vec::new();
    let mut cpu = Vec::new();
    for &len in sizes {
        assert!(len.is_multiple_of(PIECE));
        let card = host.uav_buffer(len as u64).expect("card side");
        let data: &'static mut [u8] = Box::leak(vec![0u8; len].into_boxed_slice());
        let shadow = Shadow::card_backed(card, data.as_mut_ptr(), len as u64);
        assert!(shadow.card_make_before(|size| host.uav_buffer(crate::shadow::card_hash_bytes(size))));
        shadows.push(shadow);
        cpu.push(data);
    }
    Set { shadows, cpu }
}

/// One send of `dirty` (copy index, ranges): the submitting thread's own, or handed over.
fn send_one(host: &Host, set: &Set, dirty: &[(usize, Vec<(usize, usize)>)], handed: bool) -> CardPlan {
    send_with(host, set, dirty, &[], u8::from(handed))
}

/// One send of `dirty`, and a compare of `declared` (copy index, offsets) for a submission sent
/// ahead, at `level` of the switch (0: the submitting thread's own; 1: the sends handed over;
/// 2: and the compare).
fn send_with(
    host: &Host,
    set: &Set,
    dirty: &[(usize, Vec<(usize, usize)>)],
    declared: &[(usize, Vec<(usize, usize)>)],
    level: u8,
) -> CardPlan {
    send_joining(host, set, dirty, declared, level, false)
}

/// [`send_with`]; `join`: as a submission sent ahead with `VICTORY_CARD_SYNC_JOIN` on (an upload
/// list of the submitting thread's own is left in `CardPlan::joined` for the submission's call;
/// a send handed over never is).
fn send_joining(
    host: &Host,
    set: &Set,
    dirty: &[(usize, Vec<(usize, usize)>)],
    declared: &[(usize, Vec<(usize, usize)>)],
    level: u8,
    join: bool,
) -> CardPlan {
    let dirty: Vec<(Arc<Shadow>, DirtyRanges)> =
        dirty.iter().map(|(i, ranges)| (set.shadows[*i].clone(), Arc::new(ranges.clone()))).collect();
    let declared: Vec<Declared> = declared
        .iter()
        .map(|(i, ranges)| {
            let shadow = set.shadows[*i].clone();
            let start = shadow.span().0 as usize;
            (shadow, ranges.iter().map(|&(a, b)| (start + a, start + b)).collect())
        })
        .collect();
    let flown = !declared.is_empty();
    let own = if level >= 1 { None } else { send::take(host, &dirty, None) };
    // (Started by the hand-over, as from `Host::card_take_prepared`.)
    let started = None;
    let take = CardTake {
        declared: CardDeclared::Owned(declared),
        looked: CardLooked::Owned(Vec::new()),
        sent_as: 0,
        dirty,
        whole: Vec::new(),
        own,
        streamed: None,
        deferred: level >= 1,
        beside_compare: level >= 2 && flown,
        started,
        take_here: level >= 3,
        seen: None,
    };
    // (A compare is of a submission sent ahead, as `Host::card_before` hands it over.)
    host.card_record(take, None, flown, join).expect("a plan")
}

/// Waits on the drawing queue (behind whatever is there) and for our queue's last list.
fn settle(host: &Host) {
    // SAFETY: a fence of ours; the host's queue.
    unsafe {
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        host.queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, HANDLE::default()).unwrap();
        if let Some((b, last)) = last_signalled(host) {
            b.SetEventOnCompletion(last, HANDLE::default()).unwrap();
        }
    }
}

/// The card sides and the hashes, as a list on the drawing queue reads them now.
fn read_cards(host: &Host, set: &Set) -> Vec<(Vec<u8>, Vec<u8>)> {
    let sizes: Vec<(u64, u64)> = set
        .shadows
        .iter()
        .map(|s| (s.span().1, crate::shadow::card_hash_bytes(s.card_sides().unwrap().2)))
        .collect();
    let total: u64 = sizes.iter().map(|(a, b)| a + b).sum();
    let readback = host.read_back_buffer(total).expect("readback");
    let (allocator, list) = host.make_prelude().expect("a list");
    // SAFETY: our list, live buffers, offsets inside them; waited for before the map.
    unsafe {
        allocator.Reset().unwrap();
        list.Reset(&allocator, None).unwrap();
        let mut at = 0;
        for (shadow, &(len, hashes)) in set.shadows.iter().zip(&sizes) {
            list.CopyBufferRegion(&readback, at, &shadow.buffer, 0, len);
            at += len;
            let (_, before, _) = shadow.card_sides().unwrap();
            list.CopyBufferRegion(&readback, at, before.unwrap(), 0, hashes);
            at += hashes;
        }
        list.Close().unwrap();
        host.queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        host.queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, HANDLE::default()).unwrap();
        let mut mapped = std::ptr::null_mut();
        readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: total as usize }), Some(&mut mapped)).unwrap();
        let mut out = Vec::new();
        let mut at = 0usize;
        for &(len, hashes) in &sizes {
            let card = std::slice::from_raw_parts(mapped.cast::<u8>().add(at), len as usize).to_vec();
            at += len as usize;
            let hash = std::slice::from_raw_parts(mapped.cast::<u8>().add(at), hashes as usize).to_vec();
            at += hashes as usize;
            out.push((card, hash));
        }
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        host.device.GetDeviceRemovedReason().expect("device remains healthy");
        out
    }
}

/// Ranges a title write of a round touches, as refreshes note them: runs of a few words
/// (pairs on the card) and long runs, in some of the copies.
fn round_ranges(rng: &mut Rng, sizes: &[usize], copies: usize) -> Vec<(usize, Vec<(usize, usize)>)> {
    let mut out: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
    for _ in 0..copies {
        let i = rng.below(sizes.len());
        if out.iter().any(|(j, _)| *j == i) {
            continue;
        }
        let len = sizes[i];
        let mut ranges = Vec::new();
        for _ in 0..1 + rng.below(6) {
            let (n, align) = if rng.below(3) == 0 { (4 + rng.below(4 * PIECE), 1) } else { (4 * (1 + rng.below(64)), 4) };
            let n = n.min(len);
            let a = rng.below(len - n + 1) / align * align;
            ranges.push((a, a + n));
        }
        ranges.sort_unstable();
        let mut joined: Vec<(usize, usize)> = Vec::new();
        for (a, b) in ranges {
            match joined.last_mut() {
                Some(last) if a <= last.1 => last.1 = last.1.max(b),
                _ => joined.push((a, b)),
            }
        }
        out.push((i, joined));
    }
    out
}

/// The title's write: `seed`'s bytes into `ranges` of the CPU sides of `set`.
fn write(set: &Set, ranges: &[(usize, Vec<(usize, usize)>)], seed: u64) {
    let mut rng = Rng(seed | 1);
    for (i, rs) in ranges {
        // SAFETY: the copy's CPU side, `len` bytes; the ranges lie in it. (Written while the
        // taking thread may read other ranges of it: as the title's refreshes do.)
        let cpu = unsafe { std::slice::from_raw_parts_mut(set.cpu[*i].as_ptr().cast_mut(), set.cpu[*i].len()) };
        for &(a, b) in rs {
            for byte in &mut cpu[a..b] {
                *byte = rng.next() as u8;
            }
        }
    }
}

fn snapshot(set: &Set) -> Vec<Vec<u8>> {
    set.cpu.iter().map(|c| c.to_vec()).collect()
}

/// Rounds of: the title writes, a send (own or handed over), and at once the title writes the
/// next round's ranges and this one's again (the next submission's refreshes) while the card
/// reads. Returns the rounds whose card sides were not the CPU sides as sent, and the reads.
fn rounds(host: &Host, set: &Set, sizes: &[usize], seed: u64, n: usize, handed: bool) -> (Vec<usize>, Vec<Vec<(Vec<u8>, Vec<u8>)>>) {
    let mut rng = Rng(seed);
    // First: all of each copy.
    let mut ranges: Vec<(usize, Vec<(usize, usize)>)> = sizes.iter().enumerate().map(|(i, &len)| (i, vec![(0, len)])).collect();
    write(set, &ranges, rng.next());
    let mut wrong = Vec::new();
    let mut reads = Vec::new();
    for round in 0..n {
        let expected = snapshot(set);
        let next = round_ranges(&mut rng, sizes, 1 + sizes.len() / 2);
        let racing: Vec<(usize, Vec<(usize, usize)>)> = ranges.iter().cloned().chain(next.iter().cloned()).collect();
        let racing_seed = rng.next();
        let plan = send_one(host, set, &ranges, handed);
        let read = std::thread::scope(|s| {
            let pending = plan.pending.clone();
            let racer = s.spawn(|| {
                match pending {
                    Some(pending) => pending.wait_taken(),
                    None => assert!(!handed),
                }
                write(set, &racing, racing_seed);
            });
            let read = read_cards(host, set);
            racer.join().unwrap();
            read
        });
        settle(host);
        host.card_done(plan);
        if read.iter().zip(&expected).any(|((card, _), cpu)| card != cpu) {
            wrong.push(round);
        }
        reads.push(read);
        // What the title wrote is the next round's to send.
        let mut merged: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (i, rs) in racing {
            match merged.iter_mut().find(|(j, _)| *j == i) {
                Some((_, m)) => m.extend(rs),
                None => merged.push((i, rs)),
            }
        }
        for (_, rs) in &mut merged {
            rs.sort_unstable();
            let mut joined: Vec<(usize, usize)> = Vec::new();
            for &(a, b) in rs.iter() {
                match joined.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => joined.push((a, b)),
                }
            }
            *rs = joined;
        }
        ranges = merged;
    }
    (wrong, reads)
}

const SIZES: [usize; 6] = [PIECE, 2 * PIECE, 4 * PIECE, 16 * PIECE, 3 * PIECE, 32 * PIECE];

/// The oracle: with the switch off and on, the card sides are the CPU sides as they were sent,
/// byte for byte, and so are the hashes of their pieces, while the title writes the CPU sides
/// as soon as it may (for a send handed over: once its bytes are taken). Then the mutants:
/// a take said done before it is made, and a drawing queue that does not wait for the list,
/// are both caught.
#[test]
#[ignore = "requires a D3D12 adapter; run alone (--test-threads=1)"]
fn handed_over_sends_put_the_same_bytes_on_the_card_and_the_mutants_are_caught() {
    let host = host_ready();
    let own = make_set(host, &SIZES);
    let handed = make_set(host, &SIZES);
    const ROUNDS: usize = 24;
    let (wrong_own, reads_own) = rounds(host, &own, &SIZES, 0x5eed_0001, ROUNDS, false);
    let (wrong_handed, reads_handed) = rounds(host, &handed, &SIZES, 0x5eed_0001, ROUNDS, true);
    assert!(wrong_own.is_empty(), "the submitting thread's own sends: rounds {wrong_own:?} wrong");
    assert!(wrong_handed.is_empty(), "sends handed over: rounds {wrong_handed:?} wrong");
    for (round, (a, b)) in reads_own.iter().zip(&reads_handed).enumerate() {
        for (copy, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(x.0 == y.0, "round {round}, copy {copy}: card sides differ between off and on");
            assert!(x.1 == y.1, "round {round}, copy {copy}: hashes differ between off and on");
        }
    }
    eprintln!(
        "oracle: {ROUNDS} rounds x {} copies, off and on byte-exact (card sides and hashes)",
        SIZES.len()
    );
    for (mutant, what) in [(1u8, "take said done before it is made"), (2, "the drawing queue does not wait for the list")] {
        let set = make_set(host, &SIZES);
        MUTANT.store(mutant, Ordering::Relaxed);
        let (wrong, _) = rounds(host, &set, &SIZES, 0x5eed_0002 + u64::from(mutant), 6, true);
        MUTANT.store(0, Ordering::Relaxed);
        settle(host);
        eprintln!("mutant {mutant} ({what}): rounds {wrong:?} wrong");
        assert!(!wrong.is_empty(), "mutant {mutant} ({what}) was not caught");
    }
}

/// The card's part of a submission sent ahead, as `Host::submit` puts it on the drawing queue:
/// behind a gate opened `gate_ms` later, its lists (here one, writing `writes` (copy, offset,
/// bytes) into the card sides, as its shaders do), then its compare (in the same sending; or,
/// handed over, put behind them, [`Host::put_compare`]), then a signal that is waited for.
fn run_submission(host: &Host, set: &Set, plan: &mut CardPlan, writes: &[(usize, usize, Vec<u8>)], gate_ms: u64) {
    let total: usize = writes.iter().map(|w| w.2.len()).sum();
    let (upload, mapped) = host.upload_buffer(total.max(16) as u64).expect("upload");
    let (allocator, list) = host.make_prelude().expect("a list");
    // SAFETY: our list and buffers, the offsets inside them; waited for before they go.
    unsafe {
        allocator.Reset().unwrap();
        list.Reset(&allocator, None).unwrap();
        let mut at = 0usize;
        for (copy, offset, bytes) in writes {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.add(at), bytes.len());
            list.CopyBufferRegion(&set.shadows[*copy].buffer, *offset as u64, &upload, at as u64, bytes.len() as u64);
            at += bytes.len();
        }
        list.Close().unwrap();
        let gate: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        host.queue.Wait(&gate, 1).unwrap();
        // (Mutant 5: a send handed over whose fences were left for the submission's call.)
        host.put_held();
        let mut lists = Vec::new();
        // The upload list left for this call (`VICTORY_CARD_SYNC_JOIN`), at its head.
        if let Some(joined) = plan.joined.take() {
            lists.push(Some(joined));
        }
        lists.push(Some(list.cast::<ID3D12CommandList>().unwrap()));
        if let Some(check) = plan.check.clone() {
            lists.push(Some(check));
        }
        host.queue.ExecuteCommandLists(&lists);
        if let Some(compare) = plan.compare.take() {
            host.put_compare(compare);
        }
        let done: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        host.queue.Signal(&done, 1).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(gate_ms));
        gate.Signal(1).unwrap();
        done.SetEventOnCompletion(1, HANDLE::default()).unwrap();
        host.device.GetDeviceRemovedReason().expect("device remains healthy");
    }
    drop(upload);
}

/// A value the compare never writes in `differs` (it writes a piece's flag over it).
const UNWRITTEN: u32 = 0xa5a5_a5a4;

/// The compare's results of `plan` as written, a dword per piece compared, in the plan's order.
fn raw_differs_of(plan: &CardPlan) -> Vec<u32> {
    let shared = CARD_SHARED.get().expect("the compare is made");
    let mut out = Vec::new();
    for r in plan.ranges.iter().filter(|r| r.compared) {
        for p in 0..r.span.pieces {
            // SAFETY: inside the results' mapping (the plan's slots).
            out.push(unsafe { ((shared.differs.1 as *const u32).add((r.at + p) as usize)).read_volatile() });
        }
    }
    out
}

/// [`raw_differs_of`] with each piece's flag as the landing takes it (`Host::card_back`, the
/// relay's landing): set wherever any compare of that piece of that copy in the plan set it. A
/// piece in two declared ranges (apart, in one piece) is compared twice in one pass, and a
/// flown compare stores the hash it finds, so the second may find it unchanged: which of the two
/// says so depends on the card's order, not on the level.
fn differs_of(plan: &CardPlan) -> Vec<u32> {
    let raw = raw_differs_of(plan);
    let keys: Vec<(usize, u32)> = plan
        .ranges
        .iter()
        .filter(|r| r.compared)
        .flat_map(|r| (0..r.span.pieces).map(move |p| (Arc::as_ptr(&r.shadow) as usize, r.span.first + p)))
        .collect();
    let flagged: Vec<(usize, u32)> =
        keys.iter().zip(&raw).filter(|(_, d)| **d != UNWRITTEN && **d & 1 == 1).map(|(k, _)| *k).collect();
    raw.iter().zip(&keys).map(|(&d, k)| if d != UNWRITTEN && flagged.contains(k) { d | 1 } else { d }).collect()
}

/// Each round's [`raw_differs_of`] and [`shared_pieces`], for [`shared_piece_flags_probe`].
static RAW: std::sync::Mutex<Vec<(Vec<u32>, usize)>> = std::sync::Mutex::new(Vec::new());

/// How many pieces `plan` compares more than once (in two or more of its ranges).
fn shared_pieces(plan: &CardPlan) -> usize {
    let mut keys: Vec<(usize, u32)> = plan
        .ranges
        .iter()
        .filter(|r| r.compared)
        .flat_map(|r| (0..r.span.pieces).map(move |p| (Arc::as_ptr(&r.shadow) as usize, r.span.first + p)))
        .collect();
    let all = keys.len();
    keys.sort_unstable();
    keys.dedup();
    all - keys.len()
}

/// Marks the plan's slots of `differs` as not written yet.
fn unwrite(plan: &CardPlan) {
    let shared = CARD_SHARED.get().expect("the compare is made");
    for r in plan.ranges.iter().filter(|r| r.compared) {
        for p in 0..r.span.pieces {
            // SAFETY: inside the results' mapping (the plan's slots); nothing of ours is on the card.
            unsafe { ((shared.differs.1 as *mut u32).add((r.at + p) as usize)).write_volatile(UNWRITTEN) };
        }
    }
}

/// What a round of [`compare_rounds`] saw: the card sides and hashes, and the compare's results.
type CompareRound = (Vec<(Vec<u8>, Vec<u8>)>, Vec<u32>);

/// Rounds of a submission sent ahead at `level`: the title writes, a send and a compare of
/// declared ranges, the submission's shaders write some of those ranges on the card (behind a
/// gate opened `gate_ms` later), and as soon as it may the title writes the CPU sides again.
fn compare_rounds(host: &Host, set: &Set, sizes: &[usize], seed: u64, n: usize, level: u8, gate_ms: u64) -> Vec<CompareRound> {
    compare_rounds_ahead(host, set, sizes, seed, n, level, gate_ms, None).0
}

/// The card sides and hashes as a reader put on the drawing queue between a send and its
/// submission's call saw them, per round.
type Ahead = Vec<Vec<(Vec<u8>, Vec<u8>)>>;

/// [`compare_rounds`]; with `join` (`Some(join)`: `VICTORY_CARD_SYNC_JOIN` for the send, see
/// [`send_joining`]) a reader of the card sides and hashes is also put on the drawing queue after
/// the send and before its submission's call, as a relay fetch numbered after the send would be;
/// what it saw is returned per round.
#[allow(clippy::too_many_arguments)]
fn compare_rounds_ahead(
    host: &Host,
    set: &Set,
    sizes: &[usize],
    seed: u64,
    n: usize,
    level: u8,
    gate_ms: u64,
    join: Option<bool>,
) -> (Vec<CompareRound>, Ahead) {
    let mut ahead = Vec::new();
    let mut rng = Rng(seed);
    let mut ranges: Vec<(usize, Vec<(usize, usize)>)> = sizes.iter().enumerate().map(|(i, &len)| (i, vec![(0, len)])).collect();
    write(set, &ranges, rng.next());
    let mut out = Vec::new();
    for _ in 0..n {
        // Declared: some copies, a few ranges each; written on the card: some of those.
        let mut declared: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        let mut writes: Vec<(usize, usize, Vec<u8>)> = Vec::new();
        for _ in 0..2 + rng.below(3) {
            let i = rng.below(sizes.len());
            if declared.iter().any(|(j, _)| *j == i) {
                continue;
            }
            let len = sizes[i];
            let mut rs = Vec::new();
            for _ in 0..1 + rng.below(3) {
                let n = (16 * (1 + rng.below(3 * PIECE / 16))).min(len);
                let a = rng.below(len - n + 1) / 16 * 16;
                rs.push((a, a + n));
                if rng.below(3) != 0 {
                    let w = (4 * (1 + rng.below(256))).min(n);
                    let at = a + rng.below(n - w + 1) / 4 * 4;
                    writes.push((i, at, (0..w).map(|_| rng.next() as u8).collect()));
                }
            }
            declared.push((i, rs));
        }
        let next = round_ranges(&mut rng, sizes, 1 + sizes.len() / 2);
        let racing: Vec<(usize, Vec<(usize, usize)>)> = ranges.iter().cloned().chain(next.iter().cloned()).collect();
        let racing_seed = rng.next();
        let mut plan = send_joining(host, set, &ranges, &declared, level, join == Some(true));
        assert_eq!(plan.compare.is_some(), level >= 2, "the compare is handed over from level 2");
        assert!(plan.joined.is_none() || plan.pending.is_none(), "a send handed over is never joined");
        assert_eq!(plan.joined.is_some(), join == Some(true) && level == 0, "joined only at level 0, with the join");
        unwrite(&plan);
        if join.is_some() {
            ahead.push(read_cards(host, set));
        }
        let read = std::thread::scope(|s| {
            let pending = plan.pending.clone();
            let racer = s.spawn(|| {
                if let Some(pending) = pending {
                    pending.wait_taken();
                } else {
                    assert_eq!(level, 0);
                }
                write(set, &racing, racing_seed);
            });
            run_submission(host, set, &mut plan, &writes, gate_ms);
            let read = (read_cards(host, set), differs_of(&plan));
            RAW.lock().unwrap().push((raw_differs_of(&plan), shared_pieces(&plan)));
            racer.join().unwrap();
            read
        });
        settle(host);
        if let Some(mutant) = *LAND_CHECK.lock().unwrap() {
            land_check(&plan, set, &writes, mutant);
        }
        host.card_done(plan);
        out.push(read);
        // What the title wrote is the next round's to send.
        let mut merged: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        for (i, rs) in racing {
            match merged.iter_mut().find(|(j, _)| *j == i) {
                Some((_, m)) => m.extend(rs),
                None => merged.push((i, rs)),
            }
        }
        for (_, rs) in &mut merged {
            rs.sort_unstable();
            let mut joined: Vec<(usize, usize)> = Vec::new();
            for &(a, b) in rs.iter() {
                match joined.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => joined.push((a, b)),
                }
            }
            *rs = joined;
        }
        ranges = merged;
    }
    (out, ahead)
}

/// The rounds of `b` that are not those of `a`, byte for byte (card sides, hashes, results).
fn rounds_differing(a: &[CompareRound], b: &[CompareRound]) -> Vec<usize> {
    a.iter().zip(b).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect()
}

/// What differs in round `r` of `b` from `a`: per copy, the card side's first differing byte and
/// count, the hashes' first differing byte and count; and the compare's results that differ.
fn describe_round(a: &[CompareRound], b: &[CompareRound], r: usize) -> String {
    let first = |x: &[u8], y: &[u8]| {
        let n = x.iter().zip(y).filter(|(p, q)| p != q).count();
        (n > 0).then(|| (x.iter().zip(y).position(|(p, q)| p != q).unwrap(), n))
    };
    let mut out = Vec::new();
    for (copy, (x, y)) in a[r].0.iter().zip(&b[r].0).enumerate() {
        if let Some((at, n)) = first(&x.0, &y.0) {
            out.push(format!("copy {copy} card side: {n} bytes from {at:#x}"));
        }
        if let Some((at, n)) = first(&x.1, &y.1) {
            out.push(format!("copy {copy} hashes: {n} bytes from {at:#x}"));
        }
    }
    let results: Vec<String> = a[r]
        .1
        .iter()
        .zip(&b[r].1)
        .enumerate()
        .filter(|(_, (p, q))| p != q)
        .map(|(i, (p, q))| format!("#{i} {p:#x}/{q:#x}"))
        .collect();
    if !results.is_empty() || a[r].1.len() != b[r].1.len() {
        out.push(format!("results ({} and {}): {}", a[r].1.len(), b[r].1.len(), results.join(" ")));
    }
    out.join("; ")
}

/// The oracle of `VICTORY_CARD_COPY_ASYNC=2`: with the compare noted on the submitting thread and
/// recorded and put behind the submission's lists by the recording thread, the card sides, the
/// hashes of their pieces and the compare's results are byte for byte those of levels 0 and 1,
/// with the title writing the CPU sides as soon as it may and the submission's shaders writing
/// the card sides behind a gate. Then the mutants: a drawing queue that does not wait for the
/// compare (3), and a compare that does not wait for the submission's lists (4), are caught.
#[test]
#[ignore = "requires a D3D12 adapter; run alone (--test-threads=1)"]
fn handed_over_compares_find_the_same_pieces_and_the_mutants_are_caught() {
    let host = host_ready();
    const ROUNDS: usize = 16;
    const SEED: u64 = 0x5eed_0c01;
    let mut runs = Vec::new();
    // (4: level 2 with the take's non-temporal copies, as `Host::card_before` makes it.)
    for level in [0u8, 1, 2, 3, 4] {
        let set = make_set(host, &SIZES);
        send::TAKE_NTA.store(level == 4, Ordering::Relaxed);
        runs.push(compare_rounds(host, &set, &SIZES, SEED, ROUNDS, if level == 4 { 2 } else { level }, 5));
    }
    send::TAKE_NTA.store(false, Ordering::Relaxed);
    let flagged: usize = runs[0].iter().flat_map(|r| &r.1).filter(|&&d| d & 1 == 1).count();
    let unflagged: usize = runs[0].iter().flat_map(|r| &r.1).filter(|&&d| d & 1 == 0).count();
    assert!(runs[0].iter().all(|r| !r.1.contains(&UNWRITTEN)), "level 0: a compared piece was not written");
    assert!(flagged > 0 && unflagged > 0, "the rounds flag some pieces and not others ({flagged} and {unflagged})");
    for level in [1usize, 2, 3, 4] {
        let wrong = rounds_differing(&runs[0], &runs[level]);
        let what: Vec<String> = wrong.iter().map(|&r| format!("round {r}: {}", describe_round(&runs[0], &runs[level], r))).collect();
        assert!(wrong.is_empty(), "level {level}: rounds {wrong:?} differ from level 0: {}", what.join(" | "));
    }
    eprintln!(
        "compare oracle: {ROUNDS} rounds x {} copies, levels 0, 1, 2, 3 and 4 byte-exact (card sides, hashes, {} results: {flagged} \
         pieces flagged)",
        SIZES.len(),
        flagged + unflagged
    );
    // (3: the recording thread puts the compare 40 ms late, the gate opens after 5; 4: the gate
    // holds the lists 40 ms, which the compare does not wait for.)
    for (mutant, what, gate_ms) in
        [(3u8, "the drawing queue does not wait for the compare", 5), (4, "the compare does not wait for the lists", 40)]
    {
        const N: usize = 6;
        let seed = SEED + u64::from(mutant);
        let reference = compare_rounds(host, &make_set(host, &SIZES), &SIZES, seed, N, 0, gate_ms);
        let set = make_set(host, &SIZES);
        MUTANT.store(mutant, Ordering::Relaxed);
        let broken = compare_rounds(host, &set, &SIZES, seed, N, 2, gate_ms);
        MUTANT.store(0, Ordering::Relaxed);
        settle(host);
        let wrong = rounds_differing(&reference, &broken);
        eprintln!("mutant {mutant} ({what}): rounds {wrong:?} of {N} wrong");
        assert!(!wrong.is_empty(), "mutant {mutant} ({what}) was not caught");
    }
}

/// `VICTORY_CARD_SYNC_JOIN` (on by default) with every level of `VICTORY_CARD_COPY_ASYNC`: a send
/// handed over is never joined to its submission's call (its list runs on the recording thread's
/// queue, in its place on the drawing queue by the fences), one of the submitting thread's own
/// (level 0) is. The oracle: for submissions sent ahead with the join on, the card sides, the
/// hashes and the compare's results are byte for byte those of level 0 without it, under racing
/// title writes and gated shader writes; and the order holds: a reader put on the drawing queue
/// between the send and the submission's call (a relay fetch numbered after the send) sees the
/// send done when it was handed over (as without the join), and not yet when it was joined (it
/// sees the previous round's end). Then the mutant: a handed-over send treated as joined, its
/// fences left for the head of the submission's call while its number is already out (5), is
/// caught by that reader.
#[test]
#[ignore = "requires a D3D12 adapter; run alone (--test-threads=1)"]
fn joined_and_handed_over_sends_byte_exact_and_ordered_and_the_mutant_is_caught() {
    let host = host_ready();
    const ROUNDS: usize = 12;
    const SEED: u64 = 0x5eed_0d01;
    let (reference, ahead_reference) =
        compare_rounds_ahead(host, &make_set(host, &SIZES), &SIZES, SEED, ROUNDS, 0, 5, Some(false));
    for level in [0u8, 1, 2, 3, 4] {
        let set = make_set(host, &SIZES);
        send::TAKE_NTA.store(level == 4, Ordering::Relaxed);
        let (got, ahead) =
            compare_rounds_ahead(host, &set, &SIZES, SEED, ROUNDS, if level == 4 { 2 } else { level }, 5, Some(true));
        send::TAKE_NTA.store(false, Ordering::Relaxed);
        let wrong = rounds_differing(&reference, &got);
        let what: Vec<String> = wrong.iter().map(|&r| format!("round {r}: {}", describe_round(&reference, &got, r))).collect();
        assert!(
            wrong.is_empty(),
            "join on, level {level}: rounds {wrong:?} differ from level 0 without the join: {}",
            what.join(" | ")
        );
        if level == 0 {
            // Joined: a reader ahead of the submission's call sees the previous round's end.
            let early: Vec<usize> =
                (1..ROUNDS).filter(|&r| ahead[r].iter().zip(&reference[r - 1].0).any(|(x, y)| x.0 != y.0)).collect();
            assert!(early.is_empty(), "join on, level 0: rounds {early:?}: a reader ahead of the joined list saw it");
        } else {
            let late: Vec<usize> = (0..ROUNDS).filter(|&r| ahead[r] != ahead_reference[r]).collect();
            assert!(late.is_empty(), "join on, level {level}: rounds {late:?}: a reader behind the handed-over send missed it");
        }
    }
    // (The rounds change some bytes in every round, so the two orders differ: the reader sees
    // which one it got.)
    let changed = (1..ROUNDS).filter(|&r| ahead_reference[r].iter().zip(&reference[r - 1].0).any(|(x, y)| x.0 != y.0)).count();
    assert!(changed == ROUNDS - 1, "only {changed} of {} rounds changed the card sides", ROUNDS - 1);
    eprintln!(
        "join oracle: {ROUNDS} rounds x {} copies, join on at levels 0-4 byte-exact against level 0 without it (card sides, \
         hashes, compare results); readers ahead of the call: joined see the old bytes, handed over the new",
        SIZES.len()
    );
    const N: usize = 6;
    let seed = SEED + 5;
    let (_, ahead_reference) = compare_rounds_ahead(host, &make_set(host, &SIZES), &SIZES, seed, N, 0, 5, Some(false));
    let set = make_set(host, &SIZES);
    MUTANT.store(5, Ordering::Relaxed);
    let (_, broken) = compare_rounds_ahead(host, &set, &SIZES, seed, N, 2, 5, Some(true));
    MUTANT.store(0, Ordering::Relaxed);
    host.put_held();
    settle(host);
    let wrong: Vec<usize> = (0..N).filter(|&r| broken[r] != ahead_reference[r]).collect();
    eprintln!("mutant 5 (a handed-over send taken as joined: its fences at the head of the call): rounds {wrong:?} of {N} wrong");
    assert!(!wrong.is_empty(), "mutant 5 was not caught");
}

/// The game's frame (`analysis/submit-frame-attribution-newbase-20261201.md`): 339 dirty card
/// copies and 44.6 MB a frame, here over 8 submissions; the submitting thread's time for them
/// with the switch off (take, list recorded and sent) and on (handed over; the wait for the
/// take at once, and behind 0.45 or 0.63 ms of other work: the compare and the lists' sending). Then the card sides
/// are checked against the CPU sides.
#[test]
#[ignore = "requires a D3D12 adapter; run alone (--test-threads=1); a bench"]
fn bench_card_copies_game_shaped() {
    let host = host_ready();
    let mut rng = Rng(0xbe_9c4_0001);
    // 160 copies, 64 KiB to 4 MiB (about 200 MB).
    let sizes: Vec<usize> = (0..160).map(|_| [1, 1, 2, 4, 8, 16, 64][rng.below(7)] * PIECE).collect();
    let set = make_set(host, &sizes);
    const SUBMISSIONS: usize = 8;
    const PER_SUBMISSION: usize = 339 / SUBMISSIONS;
    const BYTES_PER_COPY: usize = 44_600_000 / 339;
    // First: all of it, untimed.
    let all: Vec<(usize, Vec<(usize, usize)>)> = sizes.iter().enumerate().map(|(i, &len)| (i, vec![(0, len)])).collect();
    write(&set, &all, 7);
    for handed in [false, true] {
        let plan = send_one(host, &set, &all, handed);
        settle(host);
        host.card_done(plan);
    }
    let submission = |rng: &mut Rng| -> Vec<(usize, Vec<(usize, usize)>)> {
        let mut out: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        while out.len() < PER_SUBMISSION {
            let i = rng.below(sizes.len());
            if out.iter().any(|(j, _)| *j == i) {
                continue;
            }
            let len = sizes[i];
            // Mostly runs of a few words, and one long run of about the frame's mean.
            let mut ranges = Vec::new();
            for _ in 0..rng.below(24) {
                let n = 4 * (1 + rng.below(16));
                let a = rng.below(len - n) / 4 * 4;
                ranges.push((a, a + n));
            }
            let n = (BYTES_PER_COPY / 2 + rng.below(BYTES_PER_COPY)).min(len);
            let a = rng.below(len - n + 1) / 16 * 16;
            ranges.push((a, a + n));
            ranges.sort_unstable();
            let mut joined: Vec<(usize, usize)> = Vec::new();
            for (a, b) in ranges {
                match joined.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => joined.push((a, b)),
                }
            }
            out.push((i, joined));
        }
        out
    };
    let spin = |d: std::time::Duration| {
        let began = std::time::Instant::now();
        while began.elapsed() < d {
            std::hint::spin_loop();
        }
    };
    const FRAMES: usize = 60;
    let mut report = Vec::new();
    // (0.63 ms: the game's compare plan, 1.5 ms a frame, and sending of the lists, 3.5, over 8.)
    for (mode, overlap_us) in [
        ("off", 0),
        ("on, take waited at once", 0),
        ("on, take waited behind 0.45 ms", 450),
        ("on, take waited behind 0.63 ms", 630),
    ] {
        let handed = mode != "off";
        for s in STATS.iter().chain([&send::STATS[3]]) {
            s.store(0, Ordering::Relaxed);
        }
        let mut frames = Vec::new();
        let mut bytes = 0usize;
        for frame in 0..FRAMES + 5 {
            let mut on_thread = std::time::Duration::ZERO;
            let mut plans = Vec::new();
            for _ in 0..SUBMISSIONS {
                let ranges = submission(&mut rng);
                bytes += ranges.iter().flat_map(|(_, r)| r).map(|(a, b)| b - a).sum::<usize>();
                write(&set, &ranges, rng.next());
                let began = std::time::Instant::now();
                let plan = send_one(host, &set, &ranges, handed);
                on_thread += began.elapsed();
                if let Some(pending) = &plan.pending {
                    spin(std::time::Duration::from_micros(overlap_us));
                    let waiting = std::time::Instant::now();
                    pending.wait_taken();
                    on_thread += waiting.elapsed();
                }
                plans.push(plan);
            }
            settle(host);
            for plan in plans {
                host.card_done(plan);
            }
            if frame >= 5 {
                frames.push(on_thread.as_secs_f64() * 1e3);
            }
        }
        frames.sort_by(f64::total_cmp);
        let median = frames[frames.len() / 2];
        let p90 = frames[frames.len() * 9 / 10];
        let all = (FRAMES + 5) as f64;
        let per_frame = |ns: u64| ns as f64 / 1e6 / all;
        let line = format!(
            "{mode}: submitting thread {median:.2} ms/frame median, {p90:.2} p90 ({SUBMISSIONS} submissions, {PER_SUBMISSION} copies \
             each, {:.1} MB/frame); means per frame: send::take {:.2} ms (on whichever thread), handing over {:.2} ms, waiting for \
             the take {:.2} ms, taking thread {:.2} ms, recording thread {:.2} ms",
            bytes as f64 / all / 1e6,
            per_frame(send::STATS[3].load(Ordering::Relaxed) * 1000),
            per_frame(STATS[1].load(Ordering::Relaxed)),
            per_frame(STATS[2].load(Ordering::Relaxed)),
            per_frame(STATS[3].load(Ordering::Relaxed)),
            per_frame(STATS[4].load(Ordering::Relaxed)),
        );
        eprintln!("{line}");
        report.push(line);
    }
    // The card sides are the CPU sides.
    let read = read_cards(host, &set);
    for (i, ((card, _), cpu)) in read.iter().zip(&set.cpu).enumerate() {
        assert!(card.as_slice() == &cpu[..], "copy {i}: the card side is not the CPU side after the bench");
    }
    eprintln!("bench: card sides equal the CPU sides after all frames");
    if let Some(path) = std::env::var_os("CARD_COPY_BENCH_OUT") {
        std::fs::write(path, report.join("\n") + "\n").unwrap();
    }
}

/// As [`bench_card_copies_game_shaped`], with the compare: each submission also declares ranges
/// of some copies (the compare after its lists), and the sending of the lists (3.5 ms a frame in
/// game, 0.44 ms a submission) is spun between the hand-over and the wait for the take. Timed on
/// the submitting thread: the card copies' part of the submission (the send, the compare's
/// recording and its sending; the wait for the take), not the spin. Levels: 0 without declared
/// ranges (the sends alone), 0, 1 and 2.
#[test]
#[ignore = "requires a D3D12 adapter; run alone (--test-threads=1); a bench"]
fn bench_card_copies_and_compares_game_shaped() {
    let host = host_ready();
    let mut rng = Rng(0xbe_9c4_0002);
    let sizes: Vec<usize> = (0..160).map(|_| [1, 1, 2, 4, 8, 16, 64][rng.below(7)] * PIECE).collect();
    let set = make_set(host, &sizes);
    const SUBMISSIONS: usize = 8;
    const PER_SUBMISSION: usize = 339 / SUBMISSIONS;
    const BYTES_PER_COPY: usize = 44_600_000 / 339;
    let declared_copies: usize = std::env::var("CARD_COPY_BENCH_DECLARED").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
    let all: Vec<(usize, Vec<(usize, usize)>)> = sizes.iter().enumerate().map(|(i, &len)| (i, vec![(0, len)])).collect();
    write(&set, &all, 7);
    for level in [0u8, 1] {
        let plan = send_with(host, &set, &all, &[], level);
        settle(host);
        host.card_done(plan);
    }
    let submission = |rng: &mut Rng| -> (Vec<(usize, Vec<(usize, usize)>)>, Vec<(usize, Vec<(usize, usize)>)>) {
        let mut out: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        while out.len() < PER_SUBMISSION {
            let i = rng.below(sizes.len());
            if out.iter().any(|(j, _)| *j == i) {
                continue;
            }
            let len = sizes[i];
            let mut ranges = Vec::new();
            for _ in 0..rng.below(24) {
                let n = 4 * (1 + rng.below(16));
                let a = rng.below(len - n) / 4 * 4;
                ranges.push((a, a + n));
            }
            let n = (BYTES_PER_COPY / 2 + rng.below(BYTES_PER_COPY)).min(len);
            let a = rng.below(len - n + 1) / 16 * 16;
            ranges.push((a, a + n));
            ranges.sort_unstable();
            let mut joined: Vec<(usize, usize)> = Vec::new();
            for (a, b) in ranges {
                match joined.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => joined.push((a, b)),
                }
            }
            out.push((i, joined));
        }
        let mut declared: Vec<(usize, Vec<(usize, usize)>)> = Vec::new();
        while declared.len() < declared_copies {
            let i = rng.below(sizes.len());
            if declared.iter().any(|(j, _)| *j == i) {
                continue;
            }
            let len = sizes[i];
            let mut rs: Vec<(usize, usize)> = (0..1 + rng.below(3))
                .map(|_| {
                    let n = (16 * (1 + rng.below(2 * PIECE / 16))).min(len);
                    let a = rng.below(len - n + 1) / 16 * 16;
                    (a, a + n)
                })
                .collect();
            rs.sort_unstable();
            declared.push((i, rs));
        }
        (out, declared)
    };
    let spin = |d: std::time::Duration| {
        let began = std::time::Instant::now();
        while began.elapsed() < d {
            std::hint::spin_loop();
        }
    };
    const FRAMES: usize = 60;
    const SENDING_US: u64 = 440;
    // The lists' sending as the runtime does it (`CARD_COPY_BENCH_SENDING=lists`): closed lists
    // of small copies between two buffers of ours, sent with `ExecuteCommandLists` one at a time,
    // as many as take SENDING_US with nothing else running; else a spin.
    let real_sending = std::env::var("CARD_COPY_BENCH_SENDING").is_ok_and(|v| v == "lists");
    let scratch_a = host.uav_buffer(1 << 20).expect("a buffer");
    let scratch_b = host.uav_buffer(1 << 20).expect("a buffer");
    let sending_lists: Vec<(Prelude, ID3D12CommandList)> = (0..64)
        .map(|_| {
            let (allocator, list) = host.make_prelude().expect("a list");
            // SAFETY: our list and buffers; the copies lie inside them.
            unsafe {
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                for k in 0..64u64 {
                    list.CopyBufferRegion(&scratch_b, k * 256, &scratch_a, k * 256, 256);
                }
                list.Close().unwrap();
                let closed: ID3D12CommandList = list.cast().unwrap();
                ((allocator, list), closed)
            }
        })
        .collect();
    let send_lists = |n: usize| {
        for (_, list) in sending_lists.iter().cycle().take(n) {
            // SAFETY: a closed list of ours; its copies only touch our two buffers.
            unsafe { host.queue.ExecuteCommandLists(&[Some(list.clone())]) };
        }
    };
    let lists_per_sending = if real_sending {
        send_lists(64);
        settle(host);
        let began = std::time::Instant::now();
        send_lists(256);
        let each = began.elapsed().as_secs_f64() / 256.0;
        settle(host);
        let n = ((SENDING_US as f64 * 1e-6 / each).round() as usize).max(1);
        eprintln!("sending: {n} lists of {:.1} us each make {SENDING_US} us", each * 1e6);
        n
    } else {
        0
    };
    let mut report = Vec::new();
    for (mode, level, compares, nta) in [
        ("level 0, sends alone (no compare)", 0u8, false, false),
        ("level 0 (off)", 0, true, false),
        ("level 1 (sends beside)", 1, true, false),
        ("level 2 (sends and compare beside)", 2, true, false),
        ("level 3 (the recording beside, the take here)", 3, true, false),
        ("level 0 with the non-temporal take (not a switch value)", 0, true, true),
        ("level 4 (2 with the non-temporal take)", 2, true, true),
    ]
    .into_iter()
    .enumerate()
    // (`CARD_COPY_BENCH_MODES=1,3,6`: only those rows, for runs interleaved from outside.)
    .filter(|(i, _)| std::env::var("CARD_COPY_BENCH_MODES").map_or(true, |m| m.split(',').any(|k| k.trim() == i.to_string())))
    .map(|(_, mode)| mode)
    {
        send::TAKE_NTA.store(nta, Ordering::Relaxed);
        for s in STATS.iter().chain([&send::STATS[3]]).chain(PARTS.iter()) {
            s.store(0, Ordering::Relaxed);
        }
        let mut frames = Vec::new();
        let mut bytes = 0usize;
        let mut pieces = 0u64;
        let mut sent = std::time::Duration::ZERO;
        for frame in 0..FRAMES + 5 {
            let mut on_thread = std::time::Duration::ZERO;
            let mut plans = Vec::new();
            for _ in 0..SUBMISSIONS {
                let (ranges, declared) = submission(&mut rng);
                let declared = if compares { declared } else { Vec::new() };
                bytes += ranges.iter().flat_map(|(_, r)| r).map(|(a, b)| b - a).sum::<usize>();
                write(&set, &ranges, rng.next());
                let began = std::time::Instant::now();
                let mut plan = send_with(host, &set, &ranges, &declared, level);
                on_thread += began.elapsed();
                pieces += plan.ranges.iter().filter(|r| r.compared).map(|r| u64::from(r.span.pieces)).sum::<u64>();
                // The lists' sending (timed apart), then the compare in its place.
                let sending = std::time::Instant::now();
                if real_sending {
                    send_lists(lists_per_sending);
                } else {
                    spin(std::time::Duration::from_micros(SENDING_US));
                }
                sent += sending.elapsed();
                let began = std::time::Instant::now();
                if let Some(check) = plan.check.clone() {
                    // SAFETY: a closed list of the plan.
                    unsafe { host.queue.ExecuteCommandLists(&[Some(check)]) };
                }
                if let Some(compare) = plan.compare.take() {
                    host.put_compare(compare);
                }
                if let Some(pending) = &plan.pending {
                    pending.wait_taken();
                }
                on_thread += began.elapsed();
                plans.push(plan);
            }
            settle(host);
            for plan in plans {
                host.card_done(plan);
            }
            if frame >= 5 {
                frames.push(on_thread.as_secs_f64() * 1e3);
            }
        }
        frames.sort_by(f64::total_cmp);
        let median = frames[frames.len() / 2];
        let p90 = frames[frames.len() * 9 / 10];
        let all = (FRAMES + 5) as f64;
        let per_frame = |ns: u64| ns as f64 / 1e6 / all;
        let line = format!(
            "{mode}: submitting thread {median:.2} ms/frame median, {p90:.2} p90 ({SUBMISSIONS} submissions, {PER_SUBMISSION} copies \
             each, {:.1} MB/frame, {:.0} pieces compared/frame); means per frame: send::take {:.2} ms (on whichever thread), handing \
             over {:.2} ms, waiting for the take {:.2} ms, taking thread {:.2} ms, recording thread {:.2} ms ({:.1} compares, {:.2} ms)",
            bytes as f64 / all / 1e6,
            pieces as f64 / all,
            per_frame(send::STATS[3].load(Ordering::Relaxed) * 1000),
            per_frame(STATS[1].load(Ordering::Relaxed)),
            per_frame(STATS[2].load(Ordering::Relaxed)),
            per_frame(STATS[3].load(Ordering::Relaxed)),
            per_frame(STATS[4].load(Ordering::Relaxed)),
            STATS[6].load(Ordering::Relaxed) as f64 / all,
            per_frame(STATS[7].load(Ordering::Relaxed)),
        ) + &format!(
            "; the hand-over's steps (cumulated): list popped and reset {:.2}, fences put {:.2}, take started {:.2}, passes planned {:.2}, job sent {:.2} ms ({:.2})",
            per_frame(PARTS[0].load(Ordering::Relaxed)),
            per_frame(PARTS[1].load(Ordering::Relaxed)),
            per_frame(PARTS[2].load(Ordering::Relaxed)),
            per_frame(PARTS[3].load(Ordering::Relaxed)),
            per_frame(PARTS[4].load(Ordering::Relaxed)),
            per_frame(PARTS[5].load(Ordering::Relaxed)),
        ) + &format!(
            "; the lists' sending ({}) {:.2} ms/frame",
            if real_sending { "ExecuteCommandLists" } else { "a spin" },
            sent.as_secs_f64() * 1e3 / all,
        );
        eprintln!("{line}");
        report.push(line);
    }
    let read = read_cards(host, &set);
    for (i, ((card, _), cpu)) in read.iter().zip(&set.cpu).enumerate() {
        assert!(card.as_slice() == &cpu[..], "copy {i}: the card side is not the CPU side after the bench");
    }
    eprintln!("bench: card sides equal the CPU sides after all frames");
    if let Some(path) = std::env::var_os("CARD_COPY_BENCH_OUT") {
        std::fs::write(path, report.join("\n") + "\n").unwrap();
    }
}

/// The compare oracle's old flake (a round's result flag "not differing" at one level where
/// level 0 said "differing", the piece's hash the same): pieces compared twice in a plan (two
/// declared ranges apart in one piece) whose flown compares (mode 2) store the hash they find,
/// so the second may find the piece unchanged, in the card's order. Runs the oracle's rounds at
/// level 0 `VICTORY_PROBE_REPS` times (default 12) and at levels 1 and 3 as often: the flags as
/// written may differ between runs, the flags as landed ([`differs_of`]) and the card sides and
/// hashes never do.
#[test]
#[ignore = "requires a D3D12 adapter; run alone (--test-threads=1)"]
fn shared_piece_flags_probe() {
    let host = host_ready();
    const ROUNDS: usize = 16;
    const SEED: u64 = 0x5eed_0c01;
    let reps: usize = std::env::var("VICTORY_PROBE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    let take = || std::mem::take(&mut *RAW.lock().unwrap());
    take();
    let reference = compare_rounds(host, &make_set(host, &SIZES), &SIZES, SEED, ROUNDS, 0, 5);
    let raw_reference = take();
    let shared: usize = raw_reference.iter().map(|r| r.1).sum();
    let rounds_shared = raw_reference.iter().filter(|r| r.1 > 0).count();
    eprintln!("{rounds_shared} of {ROUNDS} rounds compare a piece twice ({shared} pieces in all)");
    assert!(shared > 0, "the rounds never compare a piece twice: the probe has no teeth");
    let (mut raw_runs, mut landed_runs) = (0usize, 0usize);
    let mut runs = 0usize;
    for rep in 0..reps {
        for level in [0u8, 1, 3] {
            let got = compare_rounds(host, &make_set(host, &SIZES), &SIZES, SEED, ROUNDS, level, 5);
            let raw = take();
            runs += 1;
            let raw_wrong: Vec<usize> =
                raw.iter().zip(&raw_reference).enumerate().filter(|(_, (a, b))| a.0 != b.0).map(|(i, _)| i).collect();
            let landed_wrong = rounds_differing(&reference, &got);
            if !raw_wrong.is_empty() {
                raw_runs += 1;
                // Only pieces compared twice may differ as written.
                for &r in &raw_wrong {
                    assert!(raw_reference[r].1 > 0, "rep {rep}, level {level}: round {r} differs as written with no piece compared twice");
                }
                eprintln!("rep {rep}, level {level}: flags as written differ in rounds {raw_wrong:?}");
            }
            if !landed_wrong.is_empty() {
                landed_runs += 1;
                let what: Vec<String> =
                    landed_wrong.iter().map(|&r| format!("round {r}: {}", describe_round(&reference, &got, r))).collect();
                eprintln!("rep {rep}, level {level}: AS LANDED differ: {}", what.join(" | "));
            }
        }
    }
    eprintln!("{runs} runs: flags as written differ in {raw_runs}, as landed (and card sides, hashes) in {landed_runs}");
    assert_eq!(landed_runs, 0, "the flags as landed, the card sides or the hashes differ");
}

/// With `Some(mutant)`, each round of [`compare_rounds_ahead`] checks what `Host::card_back`
/// would fetch of its plan ([`land_check`], under `MUTANT` = `mutant`).
static LAND_CHECK: std::sync::Mutex<Option<u8>> = std::sync::Mutex::new(None);
/// Rounds checked by [`land_check`], those where it made a compare of a piece shared by two
/// ranges say unchanged, and those where a byte the shaders wrote was left unfetched.
static LANDED: std::sync::Mutex<(usize, usize, usize)> = std::sync::Mutex::new((0, 0, 0));

/// What `Host::card_back` fetches of `plan` ([`card_back_pieces`]) holds every byte the
/// round's shaders wrote (`writes`: all inside declared ranges, all changing their pieces).
fn land_check(plan: &CardPlan, set: &Set, writes: &[(usize, usize, Vec<u8>)], mutant: u8) {
    let shared = CARD_SHARED.get().expect("the compare is made");
    // SAFETY: the results' mapping; the compare has run.
    let differs = unsafe { std::slice::from_raw_parts(shared.differs.1 as *const u32, (shared.differs.2 / 4) as usize) };
    // The race's outcome, made certain: of a piece compared twice and found differing both times,
    // the later compare says unchanged, as when the card runs it after the first one's store.
    let mut slots: Vec<((usize, u32), u32)> = Vec::new();
    for r in plan.ranges.iter().filter(|r| r.compared) {
        for p in 0..r.span.pieces {
            slots.push(((Arc::as_ptr(&r.shadow) as usize, r.span.first + p), r.at + p));
        }
    }
    let mut raced = false;
    for (k, &(key, slot)) in slots.iter().enumerate() {
        let d = differs[slot as usize];
        if slots[..k].iter().any(|(earlier, _)| *earlier == key) && d != UNWRITTEN && d & 1 == 1 {
            // SAFETY: the plan's slot of the results' mapping; nothing of ours is on the card.
            unsafe { (shared.differs.1 as *mut u32).add(slot as usize).write_volatile(d & !1) };
            raced = true;
        }
    }
    MUTANT.store(mutant, Ordering::Relaxed);
    let (pieces, _) = card_back_pieces(plan, differs, &mut std::collections::HashSet::new());
    MUTANT.store(0, Ordering::Relaxed);
    let unchanged_twice = raced;
    let holds = |copy: usize, at: usize| {
        pieces.iter().any(|&(i, lo, hi, _)| Arc::ptr_eq(&plan.ranges[i].shadow, &set.shadows[copy]) && lo <= at && at < hi)
    };
    let missed = writes.iter().any(|(copy, at, bytes)| (*at..at + bytes.len()).any(|b| !holds(*copy, b)));
    let mut t = LANDED.lock().unwrap();
    t.0 += 1;
    t.1 += usize::from(unchanged_twice);
    t.2 += usize::from(missed);
}

/// `Host::card_back` with pieces shared by two declared ranges (apart, in one piece) of
/// submissions sent ahead (the compare oracle's rounds, level 0), the race's outcome made certain
/// ([`land_check`]: the later compare says unchanged, as it does when the card runs it after the
/// first one stored its hash; on the card that is rare, see [`shared_piece_flags_probe`]): every
/// byte the shaders wrote is fetched. Mutant 6 (each range's own flag, as before) leaves bytes
/// out.
#[test]
#[ignore = "requires a D3D12 adapter; run alone (--test-threads=1)"]
fn pieces_in_two_declared_ranges_are_landed_for_both_and_mutant_6_is_caught() {
    let host = host_ready();
    const ROUNDS: usize = 16;
    const SEED: u64 = 0x5eed_0c01;
    let reps: usize = std::env::var("VICTORY_PROBE_REPS").ok().and_then(|v| v.parse().ok()).unwrap_or(6);
    let mut tally = Vec::new();
    for mutant in [0u8, 6] {
        *LANDED.lock().unwrap() = (0, 0, 0);
        *LAND_CHECK.lock().unwrap() = Some(mutant);
        for _ in 0..reps {
            compare_rounds(host, &make_set(host, &SIZES), &SIZES, SEED, ROUNDS, 0, 5);
        }
        *LAND_CHECK.lock().unwrap() = None;
        let t = *LANDED.lock().unwrap();
        eprintln!(
            "mutant {mutant}: {} rounds, the later compare of a shared piece made to say unchanged in {}, a written byte left              unfetched in {}",
            t.0, t.1, t.2
        );
        tally.push(t);
    }
    assert_eq!(tally[0].2, 0, "a byte the shaders wrote was left unfetched");
    assert!(tally[1].1 > 0, "no round compares a piece twice (no teeth)");
    assert!(tally[1].2 > 0, "mutant 6 (each range's own flag) was not caught");
}
