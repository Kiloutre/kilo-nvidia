use super::super::{Host, HostList, ID3D12CommandList, PreludeJob, PreludePlan, TwinUse, record_preludes, transition};
use super::*;
use crate::barstat::seen::{Barrier, SEEN, name};
use crate::resource::{HostTexture, Twin};
use std::cell::{Cell, RefCell};
use std::sync::atomic::AtomicBool;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_SAMPLE_DESC};
use windows::core::Interface;

thread_local! {
    /// The switch, for submissions of this thread.
    pub(super) static ON: Cell<Option<bool>> = const { Cell::new(None) };
    /// This thread's submissions kept serial with it on, and its preludes joined.
    pub(super) static KEPT: Cell<usize> = const { Cell::new(0) };
    pub(super) static JOINED: Cell<usize> = const { Cell::new(0) };
    /// And those it recorded itself as they detile.
    pub(super) static DETILING: Cell<usize> = const { Cell::new(0) };
    /// What its submissions sent ([`sent`]), while something looks.
    static SENT: RefCell<Option<Vec<Vec<usize>>>> = const { RefCell::new(None) };
}

/// The lists of a submission of this thread, as they go to the queue.
pub(in crate::host) fn sent(lists: &[Option<ID3D12CommandList>]) {
    SENT.with_borrow_mut(|sent| {
        if let Some(sent) = sent {
            sent.push(lists.iter().map(|l| l.as_ref().map_or(0, name)).collect());
        }
    });
}

/// One scene at a time: they share [`SEEN`] and the kept threads.
fn one_scene() -> MutexGuard<'static, ()> {
    static ONE: Mutex<()> = Mutex::new(());
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

const SIDE: u32 = 16;
/// A row of a texture in a buffer.
const PITCH: u32 = 256;
const BYTES: u64 = (PITCH * SIDE) as u64;
const COPY_DEST: u32 = 0x400;
const COPY_SOURCE: u32 = 0x800;

struct Random(u64);

impl Random {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

fn desc() -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(SIDE),
        Height: SIDE,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R32_UINT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    }
}

fn texture(host: &Host) -> Arc<HostTexture> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc(), D3D12_RESOURCE_STATE_COMMON, None, &mut made) }
        .expect("a texture");
    Arc::new(HostTexture::new(made.expect("made"), 0))
}

/// Two textures in the same memory.
fn aliases(host: &Host) -> [Arc<HostTexture>; 2] {
    let heap_desc = D3D12_HEAP_DESC {
        SizeInBytes: 1 << 16,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES,
        ..Default::default()
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    unsafe { host.device.CreateHeap(&heap_desc, &mut heap) }.expect("a heap");
    let heap = heap.expect("made");
    [(); 2].map(|()| {
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation; a placed texture keeps its heap alive.
        unsafe { host.device.CreatePlacedResource(&heap, 0, &desc(), D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.expect("a placed texture");
        Arc::new(HostTexture::new(made.expect("made"), 0))
    })
}

fn at(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    }
}

fn placed(buffer: &ID3D12Resource, footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
    }
}

fn within(buffer: &ID3D12Resource, offset: u64) -> D3D12_TEXTURE_COPY_LOCATION {
    let row = D3D12_SUBRESOURCE_FOOTPRINT { Format: DXGI_FORMAT_R32_UINT, Width: SIDE, Height: SIDE, Depth: 1, RowPitch: PITCH };
    placed(buffer, D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: offset, Footprint: row })
}

/// How a submission is sent.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Sending {
    Waited,
    Ahead,
    /// Prepared on this thread, sent as the thread that sends does.
    Published,
}

fn submit(host: &Host, runs: &[&HostList], parts: &[usize], sending: Sending) {
    if sending == Sending::Waited {
        let _ = host.submit(runs, parts, false, false);
        return;
    }
    let (submitted, mut sent) = host.submit(runs, parts, true, sending == Sending::Published).expect("sent ahead");
    if let Some(handoff) = sent.handoff.take() {
        // (Under the submission lock: nothing may signal a higher value before it.)
        host.send_published(*handoff);
    }
    let value = *submitted;
    // SAFETY: plain queries.
    while unsafe { host.fence.GetCompletedValue() } < value {
        std::thread::yield_now();
    }
}

/// What a scene left: each submission's lists as sent, a list as its calls of
/// barriers (those of a call in order of their resource: a plan's come in the
/// order of a hash table), and the textures' bytes.
#[derive(PartialEq, Debug)]
struct Left {
    barriers: Vec<Vec<Vec<Vec<Barrier>>>>,
    texels: Vec<Vec<u32>>,
    preludes: usize,
}

/// A submission of a scene: its lists, the order they run in (a list may be
/// named twice), and where its parts begin.
type Submission = (Vec<HostList>, Vec<usize>, Vec<usize>);

/// 3 submissions of 12 lists over 8 textures, 2 twins and 2 aliases of one
/// piece of memory, 1 that names a list twice, 1 with an upload on a prelude
/// that the PC detiles, and 1 with lists of one that the card detiles.
fn scene(host: &Host, seed: u64, on: bool, sending: Sending) -> Left {
    let mut random = Random(seed | 1);
    let textures: Vec<Arc<HostTexture>> = (0..8).map(|_| texture(host)).collect();
    let pairs: Vec<(Arc<HostTexture>, Arc<Twin>)> = (0..2)
        .map(|_| {
            crate::resource::TWINS[0].fetch_add(1, Ordering::Relaxed);
            let twin = Twin {
                colour: texture(host),
                behind: Default::default(),
                through: None,
                plane: None,
                plane_views: Default::default(),
            };
            (texture(host), Arc::new(twin))
        })
        .collect();
    let aliased = aliases(host);
    let repeated = texture(host);
    let (uploads, data) = host.upload_buffer_own(BYTES * 512).expect("upload memory");
    let mut patterns = 0u64;
    // Fills `to` with a pattern of its own.
    let write = |list: &HostList, to: &Arc<HostTexture>, patterns: &mut u64| {
        let offset = *patterns * BYTES;
        *patterns += 1;
        assert!(*patterns <= 512);
        for i in 0..BYTES / 4 {
            // SAFETY: our mapping, this pattern's part of it.
            unsafe { data.add((offset + 4 * i) as usize).cast::<u32>().write((*patterns as u32) << 16 | i as u32) };
        }
        list.settle(to, COPY_DEST);
        // SAFETY: an open list and live resources.
        unsafe { list.list.CopyTextureRegion(&at(&to.texture), 0, 0, 0, &within(&uploads, offset), None) };
    };
    let copy = |list: &HostList, from: &Arc<HostTexture>, to: &Arc<HostTexture>| {
        list.settle(from, COPY_SOURCE);
        list.settle(to, COPY_DEST);
        // SAFETY: as above.
        unsafe { list.list.CopyResource(&to.texture, &from.texture) };
    };
    // (An owner table of the process: each scene names pages of its own.)
    static SECTION: AtomicUsize = AtomicUsize::new(0x7fff_0000_0000);
    let pages = crate::alias_rt::AliasFootprint::new(SECTION.fetch_add(1, Ordering::Relaxed), &[0]);
    let mut submissions: Vec<Submission> = Vec::new();
    for _ in 0..3 {
        let lists: Vec<HostList> = (0..12)
            .map(|n| {
                let list = host.new_list().expect("a list");
                for _ in 0..1 + random.below(4) {
                    let (a, b) = (random.below(8), random.below(8));
                    if a == b || random.below(2) == 0 {
                        write(&list, &textures[a], &mut patterns);
                    } else {
                        copy(&list, &textures[a], &textures[b]);
                    }
                    // Left in a state of its own.
                    let last = [0x4, 0x8, 0x40, 0x80, 0xc0, COPY_SOURCE, COPY_DEST][random.below(7)];
                    list.settle(&textures[a], last);
                }
                let mut uses = Vec::new();
                for (p, (depth, twin)) in pairs.iter().enumerate() {
                    // Who writes the twin, and who then reads the depth texture.
                    let (needs, behind) = if n % 4 == p {
                        write(&list, &twin.colour, &mut patterns);
                        ([false; 2], [Some(true), Some(false)])
                    } else if n % 4 == p + 2 {
                        copy(&list, depth, &textures[random.below(8)]);
                        ([true, false], [None; 2])
                    } else {
                        continue;
                    };
                    uses.push(TwinUse { depth: depth.clone(), twin: twin.clone(), needs, behind, writing: false, late: false });
                }
                if n % 3 == 0 {
                    let which = &aliased[n / 3 % 2];
                    list.settle(which, 0x4);
                    let mut tracker = list.alias_tracker.lock().unwrap();
                    assert!(!tracker.record_touch(which.serial, which, &pages, 0x4));
                }
                list.close();
                // (Noted when closed: the close would bring the depth side up
                // to date itself, as for a title's list.)
                for used in uses {
                    list.twins.lock().unwrap().insert(Arc::as_ptr(&used.twin) as usize, used);
                }
                list
            })
            .collect();
        submissions.push((lists, (0..12).collect(), vec![5, 9]));
    }
    let regular = submissions.len();
    // One that names a list twice, the second time with nothing to repair.
    let lists: Vec<HostList> = (0..6)
        .map(|n| {
            let list = host.new_list().expect("a list");
            write(&list, if n == 2 { &repeated } else { &textures[n] }, &mut patterns);
            list.close();
            list
        })
        .collect();
    submissions.push((lists, vec![0, 1, 2, 3, 2, 4, 5], Vec::new()));
    // One with an upload on a prelude, detiled on the PC: it goes beside.
    let words = [3u32, 0, 0, 0, 256, 0, 256, 0x9_0001, 98, 1, 0, 0x105, 0, 0];
    let bytes = crate::resource::placed_bytes(&words).expect("a size") as usize;
    // A texture of the title's and its host copy.
    let title = |salt: usize| {
        // SAFETY: an allocation of the test's own, which stays (the texture does).
        let at = unsafe {
            use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
            let at = VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE).cast::<u8>();
            assert!(!at.is_null());
            (0..bytes).for_each(|i| at.add(i).write((i * 31 + i / 251 + salt) as u8));
            at
        };
        let resource = crate::resource::texture_at(at as u64, &words).expect("a placed texture");
        (resource, crate::resource::host_copy(resource).expect("its host copy"))
    };
    let (resource, uploaded) = title(0);
    let lists: Vec<HostList> = (0..5)
        .map(|n| {
            let list = host.new_list().expect("a list");
            write(&list, &textures[n], &mut patterns);
            if n == 1 {
                list.settle(&uploaded, 0x40);
                list.defer_prelude_upload(crate::texture::PreludeUpload::for_test(resource, uploaded.clone()).expect("its staging"));
            }
            list.close();
            list
        })
        .collect();
    submissions.push((lists, (0..5).collect(), Vec::new()));
    // One with lists of one that the card detiles: list 1 uploads it on its
    // prelude, 2 and 4 name its detiling, which is claimed by the first of
    // them that records it, in the order they run. The other lists go beside.
    let detiled = crate::gpudetile::detiler().is_some().then(|| title(7));
    if let Some((resource, copy)) = &detiled {
        crate::gpudetile::FOR_TEST.set(Some(true));
        let upload = crate::texture::PreludeUpload::for_test(*resource, copy.clone()).expect("its staging");
        crate::gpudetile::FOR_TEST.set(None);
        assert!(upload.staging().is_gpu(), "detiled on the card");
        let lists: Vec<HostList> = (0..6)
            .map(|n| {
                let list = host.new_list().expect("a list");
                write(&list, &textures[n], &mut patterns);
                match n {
                    1 => {
                        list.settle(copy, 0x40);
                        list.defer_prelude_upload(upload.clone());
                    }
                    2 | 4 => list.detile_first(upload.staging()),
                    _ => {}
                }
                list.close();
                list
            })
            .collect();
        submissions.push((lists, (0..6).collect(), Vec::new()));
    }

    let indices: std::collections::HashMap<usize, usize> = textures
        .iter()
        .chain(pairs.iter().flat_map(|(depth, twin)| [depth, &twin.colour]))
        .chain(&aliased)
        .chain([&repeated, &uploaded])
        .chain(detiled.iter().map(|(_, copy)| copy))
        .enumerate()
        .map(|(i, t)| (t.texture.as_raw() as usize, i + 1))
        .collect();
    let before = (KEPT.get(), JOINED.get(), DETILING.get());
    let mut barriers = Vec::new();
    let mut preludes = 0;
    *SEEN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Default::default());
    ON.set(Some(on));
    for (lists, order, parts) in &submissions {
        let runs: Vec<&HostList> = order.iter().map(|&i| &lists[i]).collect();
        // (What the preludes record: the lists' own barriers are recorded already.)
        *SEEN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Default::default());
        SENT.set(Some(Vec::new()));
        submit(host, &runs, parts, sending);
        let sent = SENT.take().expect("looked at");
        let calls = SEEN.lock().unwrap_or_else(|e| e.into_inner()).take().expect("looked at");
        assert_eq!(sent.len(), 1, "one submission");
        // Each list is there, in the order given, and what is between is preludes.
        let names: Vec<usize> = lists.iter().map(|l| name(&l.list)).collect();
        assert!(sent[0].iter().filter_map(|n| names.iter().position(|m| m == n)).eq(order.iter().copied()));
        preludes += sent[0].len() - runs.len();
        barriers.push(
            sent[0]
                .iter()
                .map(|list| {
                    let mut calls = calls.get(list).cloned().unwrap_or_default();
                    for call in &mut calls {
                        call.iter_mut().for_each(|b| b.1 = indices.get(&b.1).copied().unwrap_or(0));
                        call.sort_unstable();
                    }
                    calls
                })
                .collect::<Vec<_>>(),
        );
    }
    ON.set(Some(false));
    let (kept, joined, detiling) = (KEPT.get() - before.0, JOINED.get() - before.1, DETILING.get() - before.2);
    let of = |from: &[Vec<Vec<Vec<Barrier>>>], s: &[Submission]| -> usize { from.iter().zip(s).map(|(b, s)| b.len() - s.1.len()).sum() };
    if on {
        // The repeated list's alone is serial whole; of the last one, the
        // three that detile are recorded here and the rest beside.
        assert_eq!(kept, 1, "{sending:?}: submissions kept serial");
        assert_eq!(detiling, if detiled.is_some() { 3 } else { 0 }, "{sending:?}: preludes that detile");
        let beside = of(&barriers[..regular], &submissions) + of(&barriers[regular + 1..], &submissions[regular + 1..]);
        assert_eq!(joined + detiling, beside, "{sending:?}: preludes recorded beside");
    } else {
        assert_eq!((kept, joined, detiling), (0, 0, 0));
    }

    // Every texture read back (not the aliases).
    let list = host.new_list().expect("a list");
    let mut backs = Vec::new();
    for texture in textures.iter().chain(pairs.iter().flat_map(|(d, t)| [d, &t.colour])).chain([&repeated]) {
        let back = host.read_back_buffer(BYTES).expect("a buffer");
        list.settle(texture, COPY_SOURCE);
        // SAFETY: an open list and live resources.
        unsafe { list.list.CopyTextureRegion(&within(&back, 0), 0, 0, 0, &at(&texture.texture), None) };
        backs.push((back, BYTES));
    }
    for uploaded in std::iter::once(&uploaded).chain(detiled.iter().map(|(_, copy)| copy)) {
        let (mut total, mut feet) = (0u64, [D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default()]);
        // SAFETY: a live texture; plain queries.
        unsafe {
            let of = uploaded.texture.GetDesc();
            host.device.GetCopyableFootprints(&of, 0, 1, 0, Some(feet.as_mut_ptr()), None, None, Some(&mut total));
        }
        let back = host.read_back_buffer(total).expect("a buffer");
        list.settle(&uploaded, COPY_SOURCE);
        // SAFETY: an open list and live resources.
        unsafe { list.list.CopyTextureRegion(&placed(&back, feet[0]), 0, 0, 0, &at(&uploaded.texture), None) };
        backs.push((back, total));
    }
    list.close();
    submit(host, &[&list], &[], Sending::Waited);
    let texels: Vec<Vec<u32>> = backs
        .iter()
        .map(|(back, bytes)| {
            let mut data: *mut std::ffi::c_void = std::ptr::null_mut();
            // SAFETY: our buffer, within its size; the copy has run.
            unsafe {
                back.Map(0, None, Some(&mut data)).expect("mapped");
                let texels = std::slice::from_raw_parts(data.cast::<u32>(), (*bytes / 4) as usize);
                // (What lies beyond a row is whatever the pooled buffer held.)
                let kept = if *bytes == BYTES {
                    texels.chunks((PITCH / 4) as usize).flat_map(|row| row[..SIDE as usize].to_vec()).collect()
                } else {
                    texels.to_vec()
                };
                back.Unmap(0, None);
                kept
            }
        })
        .collect();
    assert_eq!(host.log_messages(), None, "{sending:?}: the debug layer");
    let arrived = texels.iter().rev().take(1 + usize::from(detiled.is_some()));
    assert!(arrived.into_iter().all(|t| t.iter().any(|&t| t != 0)), "the uploads arrived");
    Left { barriers, texels, preludes }
}

/// A seeded run of submissions with the switch at 0 and 1, sent each way: the
/// same barriers on the same lists in the same places, and every texture the
/// same (with the debug layer's word, in a diagnostics build with
/// `VICTORY_D3D12_DEBUG=1`).
#[test]
fn prelude_beside_matches_line() {
    let Some(host) = super::super::host() else {
        eprintln!("no D3D12 device: skipped");
        return;
    };
    let _scene = one_scene();
    let _view = crate::watch::one_view_test();
    for sending in [Sending::Waited, Sending::Ahead, Sending::Published] {
        for seed in [0x9e37_79b9_7f4a_7c15u64, 0x2545_f491_4f6c_dd1d, 77] {
            let line = scene(host, seed, false, sending);
            assert!(line.preludes > 30, "{} preludes", line.preludes);
            for round in 0..4 {
                let beside = scene(host, seed, true, sending);
                assert_eq!(line.barriers, beside.barriers, "{sending:?} seed {seed:#x} round {round}: the barriers");
                assert!(line.texels == beside.texels, "{sending:?} seed {seed:#x} round {round}: the textures");
            }
        }
    }
    ON.set(None);
}

/// A plan of `n` transitions of `textures`, there and back.
fn plan(textures: &[Arc<HostTexture>], n: usize) -> PreludePlan {
    let state = |s: i32| D3D12_RESOURCE_STATES(s);
    PreludePlan {
        syncs: Vec::new(),
        aliasing: Vec::new(),
        to_copy: Vec::new(),
        barriers: (0..n)
            .map(|i| {
                let (from, to) = if i / textures.len() % 2 == 0 { (0x40, 0x4) } else { (0x4, 0x40) };
                transition(&textures[i % textures.len()].texture, state(from), state(to))
            })
            .collect(),
        uploads: Vec::new(),
        detiles: Vec::new(),
        _aliased: textures.to_vec(),
        submission: 0,
    }
}

fn closed_list(host: &Host) -> HostList {
    let list = host.new_list().expect("a list");
    list.close();
    list
}

/// Keeps every kept thread busy until dropped.
struct Busy(Arc<AtomicBool>);

impl Busy {
    fn new() -> Busy {
        let (go_on, held) = (Arc::new(AtomicBool::new(false)), Arc::new(AtomicUsize::new(0)));
        let threads = crate::shadow::kept_threads();
        for _ in 0..threads {
            let (go_on, held) = (go_on.clone(), held.clone());
            crate::shadow::run_detached(Box::new(move || {
                held.fetch_add(1, Ordering::AcqRel);
                let began = Instant::now();
                while !go_on.load(Ordering::Acquire) && began.elapsed().as_secs() < 10 {
                    std::thread::yield_now();
                }
            }));
        }
        wait_until("every kept thread is busy", || held.load(Ordering::Acquire) >= threads);
        Busy(go_on)
    }
}

impl Drop for Busy {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

fn wait_until(what: &str, there: impl Fn() -> bool) {
    let began = Instant::now();
    while !there() {
        assert!(began.elapsed().as_secs() < 8, "{what}");
        std::thread::yield_now();
    }
}

/// With no thread free the line records every plan itself and waits for
/// nobody; the jobs, run after the lists and the plans are gone, find nothing
/// to claim and let go of the board.
#[test]
fn a_late_job_finds_no_plan() {
    let Some(host) = super::super::host() else { return };
    let _scene = one_scene();
    let textures: Vec<_> = (0..3).map(|_| texture(host)).collect();
    let lists: Vec<HostList> = (0..9).map(|_| closed_list(host)).collect();
    let runs: Vec<&HostList> = lists.iter().collect();
    ON.set(Some(true));
    let mut preludes = begin(&runs).expect("beside");
    ON.set(None);
    let busy = Busy::new();
    for (i, list) in runs.iter().enumerate() {
        if preludes.put(i, PreludeJob { list: *list, plan: plan(&textures, 6) }) {
            preludes.hand_over();
        }
    }
    preludes.hand_over();
    assert_eq!(preludes.jobs, 3);
    let board = preludes.board.clone();
    let mut sent = Vec::new();
    for (i, list) in runs.iter().enumerate() {
        preludes.place(i, &mut sent);
        sent.push(list.list.cast().ok());
    }
    preludes.join(&mut sent);
    assert_eq!(sent.len(), 18);
    for (i, list) in lists.iter().enumerate() {
        let prelude = list.prelude.lock().unwrap().as_ref().map(|p| name(&p.0.1)).expect("its prelude");
        assert_eq!(sent[2 * i].as_ref().map(name), Some(prelude));
        assert_eq!(sent[2 * i + 1].as_ref().map(name), Some(name(&list.list)));
    }
    assert_eq!(Arc::strong_count(&textures[0]), 1, "no plan is kept");
    drop((sent, lists));
    drop(busy);
    wait_until("the late jobs ended", || Arc::strong_count(&board) == 1);
    assert_eq!(board.next.load(Ordering::Acquire), 9);
}

/// A panic before the join: what is begun ends before the lists go, and
/// nothing begins after it.
#[test]
fn a_panic_before_the_join_waits_for_what_is_begun() {
    let Some(host) = super::super::host() else { return };
    let _scene = one_scene();
    let textures: Vec<_> = (0..3).map(|_| texture(host)).collect();
    let lists: Vec<HostList> = (0..16).map(|_| closed_list(host)).collect();
    let board: Mutex<Option<Arc<Board>>> = Mutex::new(None);
    let unwound = AtomicBool::new(false);
    /// The recording threads hold these too (`PreludeJob`).
    struct Shared<'a>(&'a [HostList], &'a [Arc<HostTexture>]);
    // SAFETY: as `PreludeJob`; the test's threads only take their preludes' locks.
    unsafe impl Sync for Shared<'_> {}
    let shared = Shared(&lists, &textures);
    let shared = &shared;
    // A recording that is begun stays begun until this is let go.
    let stuck: Vec<_> = lists.iter().map(|l| l.prelude.lock().unwrap()).collect();
    std::thread::scope(|s| {
        s.spawn(|| {
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let Shared(lists, textures) = shared;
                let runs: Vec<&HostList> = lists.iter().collect();
                ON.set(Some(true));
                let mut preludes = begin(&runs).expect("beside");
                *board.lock().unwrap() = Some(preludes.board.clone());
                for (i, list) in runs.iter().enumerate() {
                    if preludes.put(i, PreludeJob { list: *list, plan: plan(textures, 6) }) {
                        preludes.hand_over();
                    }
                }
                wait_until("a plan is begun", || preludes.board.next.load(Ordering::Acquire) > 0);
                panic!("(of the test)");
            }));
            assert!(ended.is_err());
            unwound.store(true, Ordering::Release);
        });
        wait_until("the board is shut", || {
            board.lock().unwrap().as_ref().is_some_and(|b| b.next.load(Ordering::Acquire) == SHUT)
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        let waited = !unwound.load(Ordering::Acquire);
        drop(stuck);
        assert!(waited, "it waits for the recording that is begun");
    });
    assert!(unwound.load(Ordering::Acquire));
    let board = board.into_inner().unwrap().expect("a board");
    assert!(board.claim().is_none());
    assert_eq!(Arc::strong_count(&textures[0]), 1, "no plan is kept");
    wait_until("the jobs ended", || Arc::strong_count(&board) == 1);
}

#[test]
fn a_list_named_twice_keeps_the_serial_path() {
    let Some(host) = super::super::host() else { return };
    let lists: Vec<HostList> = (0..3).map(|_| closed_list(host)).collect();
    ON.set(Some(true));
    let before = KEPT.get();
    begin(&[&lists[0], &lists[1], &lists[2]]).expect("beside").join(&mut []);
    assert!(begin(&[&lists[0], &lists[1], &lists[0]]).is_none());
    assert_eq!(KEPT.get(), before + 1);
    ON.set(Some(false));
    assert!(begin(&[&lists[0], &lists[1]]).is_none());
    assert_eq!(KEPT.get(), before + 1);
    ON.set(None);
}

/// The line's time a submission: 1.1 ms of steps with two passes over the
/// kept threads, the plans made along it, and 180 us behind it; the preludes
/// (6 barriers) recorded on the line, as now (`land::each_under`), or beside.
/// `cargo test --release -p victory-gpu --lib -- --ignored --nocapture prelude_beside_bench`
#[test]
#[ignore = "benchmark"]
fn prelude_beside_bench() {
    let Some(host) = super::super::host() else { return };
    let _scene = one_scene();
    let textures: Vec<_> = (0..6).map(|_| texture(host)).collect();
    let lists: Vec<HostList> = (0..12).map(|_| closed_list(host)).collect();
    let runs: Vec<&HostList> = lists.iter().collect();
    let spin = |us: u64| {
        let from = Instant::now();
        while (from.elapsed().as_nanos() as u64) < us * 1000 {
            std::hint::spin_loop();
        }
    };
    #[derive(Clone, Copy, Debug, PartialEq)]
    enum How {
        /// The submission without its preludes.
        None,
        Inline,
        Under,
        Beside,
    }
    let submission = |how: How, plans: usize| -> u64 {
        ON.set(Some(how == How::Beside));
        let began = Instant::now();
        let mut preludes = begin(&runs);
        let mut pending = Vec::new();
        for (i, list) in runs.iter().enumerate() {
            spin(70);
            if i == 3 || i == 8 {
                crate::shadow::wide_each_scoped(32, 1, &|_, _| spin(20));
            }
            if how != How::None && (i + 1) * plans / 12 > i * plans / 12 {
                let job = PreludeJob { list: *list, plan: plan(&textures, 6) };
                match &mut preludes {
                    Some(p) => {
                        if p.put(i, job) {
                            p.hand_over();
                        }
                    }
                    None => pending.push((i, job)),
                }
            }
        }
        match how {
            How::Inline => pending.iter().for_each(|(_, job)| {
                // SAFETY: `lists` outlives this.
                std::hint::black_box(unsafe { (*job.list).record_prelude(&job.plan) });
            }),
            How::Under => drop(std::hint::black_box(record_preludes(&pending))),
            How::None | How::Beside => {}
        }
        let mut sent = Vec::new();
        if let Some(p) = &mut preludes {
            p.hand_over();
            (0..runs.len()).for_each(|i| p.place(i, &mut sent));
        }
        spin(180);
        if let Some(p) = preludes {
            p.join(&mut sent);
        }
        began.elapsed().as_nanos() as u64
    };
    const HOWS: [How; 4] = [How::None, How::Inline, How::Under, How::Beside];
    for plans in [4usize, 6] {
        let mut sums = [0u64; 4];
        for how in HOWS {
            (0..200).for_each(|_| {
                submission(how, plans);
            });
        }
        let before: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
        const ROUNDS: usize = 24;
        const EACH: usize = 100;
        for round in 0..ROUNDS {
            // (There and back: what drifts falls on all alike.)
            for i in 0..4 {
                let i = if round % 2 == 0 { i } else { 3 - i };
                sums[i] += (0..EACH).map(|_| submission(HOWS[i], plans)).sum::<u64>();
            }
        }
        let n = (ROUNDS * EACH) as f64;
        let frame = |i: usize| sums[i] as f64 / n * 20.0 / 1e6;
        let stat = |i: usize| (STATS[i].load(Ordering::Relaxed) - before[i]) as f64 / n;
        println!(
            "{plans} preludes a submission, 20 submissions a frame, line ms a frame: none {:.3}; on the line +{:.3}; each_under +{:.3}; \
             beside +{:.3}. Beside, a submission: {:.2} recorded by the line at the join, {:.2} jobs, {:.1} us handing over, {:.1} us at the \
             join ({:.1} waiting), the others {:.1} us recording",
            frame(0),
            frame(1) - frame(0),
            frame(2) - frame(0),
            frame(3) - frame(0),
            stat(2),
            stat(3),
            stat(4) / 1e3,
            stat(5) / 1e3,
            stat(6) / 1e3,
            stat(7) / 1e3,
        );
    }
    ON.set(None);
}
