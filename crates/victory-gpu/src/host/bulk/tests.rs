use super::*;

const MIB: usize = 1 << 20;

/// What a layout puts in its slots, as (copy, offset, len) in order.
fn flattened(layout: &Layout) -> Vec<(usize, usize, usize)> {
    layout.batches.iter().flatten().map(|r| (r.copy, r.offset, r.len)).collect()
}

/// The pieces of `ranges` of the copies `eligible` allows, joined where
/// one ends where the next starts in the same copy.
fn joined(flat: &[(usize, usize, usize)]) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    for &(copy, at, len) in flat {
        match out.last_mut() {
            Some(last) if last.0 == copy && last.1 + last.2 == at => last.2 += len,
            _ => out.push((copy, at, len)),
        }
    }
    out
}

#[test]
fn a_load_sized_send_never_holds_more_than_its_slots() {
    // The shape of the world-load send on the new base: 1.7 to 2 GiB over a
    // few hundred copies, long runs, some split.
    let mut owned: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut total = 0usize;
    let mut i = 0usize;
    while total < 1994 * MIB {
        let len = (1 + (i * 7919) % 23) * MIB + (i * 4099) % (64 << 10);
        let runs = if i % 3 == 0 {
            vec![(0, len / 2), (len / 2 + 4096, len + 4096)]
        } else {
            vec![(4096, 4096 + len)]
        };
        total += runs.iter().map(|&(a, b)| b - a).sum::<usize>();
        owned.push(runs);
        i += 1;
    }
    let eligible = vec![true; owned.len()];
    let ranges: Vec<&[(usize, usize)]> = owned.iter().map(Vec::as_slice).collect();
    let layout = plan(&eligible, &ranges, MIN_BYTES, SLOT_BYTES).expect("streams");
    assert_eq!(layout.bytes, total as u64);
    // Each batch is one slot's worth, its regions inside the slot and
    // packed one after the other.
    for batch in &layout.batches {
        let mut at = 0;
        for r in batch {
            assert_eq!(r.slot_offset, at, "regions fill the slot in order");
            assert!(r.len > 0 && r.slot_offset + r.len <= SLOT_BYTES);
            at += r.len;
        }
        assert!(at <= SLOT_BYTES);
    }
    // Every batch but the last fills its slot.
    for batch in &layout.batches[..layout.batches.len() - 1] {
        assert_eq!(batch.iter().map(|r| r.len).sum::<usize>(), SLOT_BYTES);
    }
    assert_eq!(layout.batches.len(), total.div_ceil(SLOT_BYTES));
    // The ranges go up whole, once, in their order.
    let expected: Vec<(usize, usize, usize)> =
        owned.iter().enumerate().flat_map(|(c, rs)| rs.iter().map(move |&(a, b)| (c, a, b - a))).collect();
    assert_eq!(joined(&flattened(&layout)), expected);
    // The staging the bounded path holds at once: its slots, against the
    // one buffer of the whole send the ordinary path makes.
    let bounded = (SLOTS * SLOT_BYTES) as u64;
    assert_eq!(bounded, 96 * MIB as u64);
    assert!(bounded * 20 < layout.bytes, "{} MiB at once for {} MiB sent", bounded >> 20, layout.bytes >> 20);
}

#[test]
fn ineligible_copies_stay_out_and_small_sends_stay_ordinary() {
    let big = vec![(0usize, 100 * MIB)];
    let other = vec![(0usize, 50 * MIB)];
    let ranges: Vec<&[(usize, usize)]> = vec![big.as_slice(), other.as_slice(), big.as_slice()];
    // 100 + 100 MiB eligible: past 128 MiB, the middle copy left out.
    let layout = plan(&[true, false, true], &ranges, MIN_BYTES, SLOT_BYTES).unwrap();
    assert_eq!(layout.streamed, vec![true, false, true]);
    assert_eq!(layout.bytes, 200 * MIB as u64);
    assert!(flattened(&layout).iter().all(|&(c, _, _)| c != 1));
    // 100 MiB eligible is under the threshold: the ordinary path.
    assert!(plan(&[true, true, false], &[big.as_slice(), &[][..], big.as_slice()], MIN_BYTES, SLOT_BYTES).is_none());
    assert!(plan(&[], &[], MIN_BYTES, SLOT_BYTES).is_none());
}

#[test]
fn a_range_crossing_slots_is_split_at_their_edges() {
    let ranges = [(5usize, 5 + 3 * 1000 + 17)];
    let layout = plan(&[true], &[&ranges[..]], 1, 1000).unwrap();
    let lens: Vec<usize> = flattened(&layout).iter().map(|r| r.2).collect();
    assert_eq!(lens, vec![1000, 1000, 1000, 17]);
    let offsets: Vec<usize> = flattened(&layout).iter().map(|r| r.1).collect();
    assert_eq!(offsets, vec![5, 1005, 2005, 3005]);
}

#[test]
fn too_many_regions_keep_the_ordinary_path() {
    let runs: Vec<(usize, usize)> = (0..MAX_REGIONS + 1).map(|i| (i * 8192, i * 8192 + 4096)).collect();
    assert!(plan(&[true], &[&runs[..]], 1, SLOT_BYTES).is_none());
}

#[test]
fn a_slot_is_free_once_its_fence_is_reached_else_the_soonest_is_waited_for() {
    assert_eq!(pick(&[], 5), None);
    assert_eq!(pick(&[7, 3, 9], 5), Some((1, true)));
    assert_eq!(pick(&[7, 6, 9], 5), Some((1, false)));
    // A lost device reaches nothing.
    assert_eq!(pick(&[0, 1], u64::MAX), Some((0, false)));
}

/// Native: a 136 MiB send over two copies plus a short scatter, through
/// [`Host::card_before`] with the switch on. The card sides read back as
/// the CPU sides were when the send was taken, though the CPU sides change
/// right after; the ring held no more than its slots; the short run kept
/// its ordinary send memory.
#[test]
#[ignore = "requires native D3D12, in its own process"]
fn bounded_send_lands_the_bytes_taken_with_slots_only() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};

    struct Source {
        start: usize,
        shadow: std::sync::Arc<crate::shadow::Shadow>,
    }
    impl Source {
        fn new(len: usize) -> Self {
            // SAFETY: a private range standing for a title allocation.
            let start = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
            assert_ne!(start, 0);
            crate::shadow::register(start, start as u64, len as u64);
            let shadow = crate::shadow::find(start as u64, len as u64).unwrap();
            assert!(shadow.carded(), "the test needs room for a card buffer of {len} bytes");
            Self { start, shadow }
        }
        fn write(&self, from: usize, to: usize, version: u8) {
            let data = self.shadow.card_data() as *mut u8;
            // SAFETY: the CPU side of the copy, the test holds the
            // submission lock and nothing else writes it.
            let bytes = unsafe { std::slice::from_raw_parts_mut(data.add(from), to - from) };
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = pattern(from + i, version);
            }
            self.shadow.resend(from, to);
        }
    }
    impl Drop for Source {
        fn drop(&mut self) {
            crate::shadow::unregister(self.start, self.start as u64);
            // SAFETY: the test's own allocation, no list uses it any more.
            let _ = unsafe { VirtualFree(self.start as *mut _, 0, MEM_RELEASE) };
        }
    }
    fn pattern(at: usize, version: u8) -> u8 {
        ((at ^ (at >> 8) ^ (at >> 19)) as u8).wrapping_add(version)
    }
    fn finish(host: &Host) {
        // SAFETY: test-owned fence and event, held until completion.
        unsafe {
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            host.queue.Signal(&fence, 1).unwrap();
            wait_host_fence(&fence, 1, event, "bounded send fixture");
            let _ = windows::Win32::Foundation::CloseHandle(event);
        }
    }
    fn read(host: &Host, source: &Source, at: usize, len: usize) -> Vec<u8> {
        let (readback, data) = host.shared_buffer_own(len as u64).unwrap();
        let reader = host.make_prelude().unwrap();
        // SAFETY: a private list; source and readback live through finish.
        unsafe {
            reader.1.Reset(&reader.0, None).unwrap();
            reader.1.CopyBufferRegion(&readback, 0, &source.shadow.buffer, at as u64, len as u64);
            reader.1.Close().unwrap();
            host.queue.ExecuteCommandLists(&[Some(reader.1.cast().unwrap())]);
        }
        finish(host);
        // SAFETY: the copy ran; inside the mapping.
        unsafe { std::slice::from_raw_parts(data, len) }.to_vec()
    }
    fn equal(bytes: &[u8], start: usize, version: u8) {
        if let Some((i, &got)) = bytes.iter().enumerate().find(|&(i, v)| *v != pattern(start + i, version)) {
            panic!("byte {:#x}: {got:#x}, expected {:#x}", start + i, pattern(start + i, version));
        }
    }

    let host = host().expect("D3D12 device");
    FORCE.store(true, Ordering::Relaxed);
    let _submitted = host.submitted.lock().unwrap();
    let first = Source::new(72 * MIB);
    let second = Source::new(64 * MIB);
    let scatter = Source::new(MIB);
    first.write(0, 72 * MIB, 11);
    second.write(0, 64 * MIB, 19);
    scatter.write(8, 12, 26);
    let streamed_before = STATS[1].load(Ordering::Relaxed);
    let plan = host.card_before(&[], &Default::default(), false).expect("a plan");
    // Taken: what the CPU sides hold from here is a later submission's.
    first.write(0, 72 * MIB, 99);
    assert_eq!(STATS[1].load(Ordering::Relaxed) - streamed_before, 136 * MIB as u64, "both long copies streamed");
    assert!(ring_bytes() <= (SLOTS * SLOT_BYTES) as u64, "ring {} MiB", ring_bytes() >> 20);
    assert!(plan.sends.is_some(), "the short scatter keeps its ordinary send memory");
    equal(&read(host, &first, 0, 72 * MIB), 0, 11);
    equal(&read(host, &second, 0, 64 * MIB), 0, 19);
    equal(&read(host, &scatter, 8, 4), 8, 26);
    host.card_done(plan);
    // The next send takes the newer bytes.
    let next = host.card_before(&[], &Default::default(), false).expect("a plan");
    equal(&read(host, &first, 0, 72 * MIB), 0, 99);
    host.card_done(next);
    FORCE.store(false, Ordering::Relaxed);
    assert_eq!(host.log_messages(), None);
}
