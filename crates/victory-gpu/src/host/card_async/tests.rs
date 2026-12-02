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
    let dirty: Vec<(Arc<Shadow>, DirtyRanges)> =
        dirty.iter().map(|(i, ranges)| (set.shadows[*i].clone(), Arc::new(ranges.clone()))).collect();
    let own = if handed { None } else { send::take(host, &dirty, None) };
    let take = CardTake {
        declared: CardDeclared::Owned(Vec::new()),
        looked: CardLooked::Owned(Vec::new()),
        sent_as: 0,
        dirty,
        whole: Vec::new(),
        own,
        streamed: None,
        deferred: handed,
    };
    host.card_record(take, None, false).expect("a plan")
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
