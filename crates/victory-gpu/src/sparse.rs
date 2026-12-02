//! Sparse host copies: GPU sides in the PC's memory that hold only their
//! non-zero 64 KiB tiles. Three launch-time switches, each off by default and
//! read once, one per population ([`Kind`]):
//! - `VICTORY_SPARSE_ONE_SIDED=1`: title buffers' copies the card refused that
//!   would be one-sided in a write-back buffer of their own;
//! - `VICTORY_SPARSE_WINDOWS=1`: windows of title memory outside buffers that
//!   the card refused (one-sided ones, and `VICTORY_WINDOWS_OWN`'s second
//!   sides);
//! - `VICTORY_SPARSE_CARD_ALL=1`: `VICTORY_CARD_ALL`'s second sides in system
//!   memory of title buffers' copies the card refused;
//! - `VICTORY_SPARSE_CARD_WINDOWS` (on unless `=0` since the s20 test window): windows the
//!   card *accepted* (their side in the card's own memory), with tiles from a second pool of heaps in the
//!   card's memory ([`Kind::CardWindow`], [`card_windows_on`]). Their tiles are cleared by
//!   the card when given (`VICTORY_SPARSE_CARD_CLEAR`, on unless `=0`: [`card_clear_on`]), so
//!   tiles given back are given again.
//!
//! The text below tells the story for the first population; the others are
//! the same mechanism on another population of the same kind of buffer (a
//! write-back side in the PC's memory that shaders read).
//!
//! A title buffer's copy that the card's memory refused, bigger than the
//! pool cuts (4 MiB), was one write-back buffer of its own in the PC's memory
//! (`Host::shared_buffer_own`): the page census of 2026-12-01 counted ~400
//! of them, 2,252 MB committed, 1,620 MB resident, 1,125 MB of it zero
//! pages. On this PC's card a new write-back buffer is wholly resident from
//! its creation, written or not (`analysis/rebase-20261201/nvidia-wb-probe.txt`),
//! so leaving zeros unwritten saves nothing there.
//!
//! With the switch such a copy gets two sides instead: its CPU mirror (as a
//! copy in the card's memory has: a temporary file's pages, or none with
//! `VICTORY_MIRROR_LAZY`), and as the side shaders read a **reserved buffer**
//! (`CreateReservedResource`: an address range and no memory) whose 64 KiB
//! tiles are given memory from a pool of write-back heaps in the PC's
//! memory only where the copy holds something other than zeros. A tile with
//! no memory reads as zeros on the card (tiled resources tier 2 and up; this
//! card is tier 4) and what is written to it is dropped.
//!
//! The rules ([`Side`]):
//! - A tile is given memory (`UpdateTileMappings` on the copy queue, waited
//!   for: [`crate::host::with_copy_queue_sync`]) before anything the card
//!   runs can write it or read bytes other than zeros from it, and never
//!   taken back while the copy lives. Given tiles are zeros first (the CPU
//!   clears them through the pool's mapping; in the card's pool the card
//!   clears them in a scratch reserved buffer before they are mapped into
//!   the side), so a tile reads the same before and after.
//! - The CPU's changes reach the side by the sends, which take the changed
//!   ranges in one place (`shadow::card_dirty`): there, a tile without memory
//!   whose changed bytes are not all zeros is given memory first
//!   (`Shadow::sparse_ready`). Zeros into a tile without memory are dropped,
//!   which leaves what it reads (zeros) as it was.
//! - The card writes a copy only where a write is declared (`gpu_writes`:
//!   that range is given memory) or through shaders (`shader_writes`, an
//!   unordered-access view or a root UAV made on it, stores kept by
//!   address): then every tile is given memory ([`Side::dense`]), as the
//!   shaders may store anywhere in it.
//! - The tiles go back to the pool when the reserved buffer is destroyed
//!   (an object of ours in its private data, as `pool.rs` gives pieces back),
//!   so a submission still holding it never reads a tile given to another.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// The card's tile.
pub(crate) const TILE: usize = 64 << 10;
/// Tiles of one pool heap (64 MiB).
const HEAP_TILES: u32 = 1024;
/// Copies of this size or more are made sparse (unless `VICTORY_SPARSE_LEAST_KB`
/// says otherwise, [`least`]): the smaller ones are pieces of the pool's shared
/// blocks (`pool::BUFFER_MOST`), not buffers of their own, and a mapping call
/// for a few tiles costs more than the tiles.
pub(crate) const LEAST: u64 = 4 << 20;

/// The populations of sparse sides, each behind its own switch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Kind {
    /// A title buffer's copy that would have been one-sided (`VICTORY_SPARSE_ONE_SIDED`).
    OneSided = 0,
    /// A window that would have been one-sided (`VICTORY_SPARSE_WINDOWS`).
    Window = 1,
    /// A window's second side in system memory with `VICTORY_WINDOWS_OWN`
    /// (`VICTORY_SPARSE_WINDOWS`).
    WindowOwn = 2,
    /// A title buffer's second side in system memory with `VICTORY_CARD_ALL`
    /// (`VICTORY_SPARSE_CARD_ALL`). Counted in the card's bytes as the side it
    /// replaces was (`shadow::card_for`).
    CardAll = 3,
    /// A window whose side is in the card's own memory (`VICTORY_SPARSE_CARD_WINDOWS`): its
    /// tiles come from heaps in the card's memory ([`CARD_POOL`]), cleared by the card's copy
    /// queue when given ([`card_clear_on`]) and so reused once given back; with
    /// `VICTORY_SPARSE_CARD_CLEAR=0`, never reused (a heap in the card's memory cannot be
    /// cleared through a CPU mapping, and a new heap is trusted to be zeros). Counted in the windows' card bytes by its whole size, as the side it
    /// replaces was (`shadow::window_room_for`); the census counts its pool heaps instead.
    CardWindow = 4,
}

const KINDS: usize = 5;

/// Whether sides of `kind` are counted in the card's bytes by their whole size, as the
/// side they replace (`shadow::card_for`, `shadow::window_room_for`).
pub(crate) fn counted_whole(kind: Kind) -> bool {
    matches!(kind, Kind::CardAll | Kind::CardWindow)
}

fn switch(name: &str) -> bool {
    std::env::var_os(name).is_some_and(|v| v == "1")
}

/// `VICTORY_SPARSE_ONE_SIDED=1`: title buffers' copies that would be one-sided
/// in a write-back buffer of their own are made with a mirror and a sparse
/// side. Read once: a launch-time switch (memory ownership cannot change under
/// copies already made).
pub(crate) fn one_sided_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_SPARSE_ONE_SIDED"))
}

/// `VICTORY_SPARSE_WINDOWS` (on unless `=0`; default since 2026-12-01): windows the card refused
/// get a mirror (or none, with `VICTORY_MIRROR_LAZY`) and a sparse side instead of one
/// write-back side, and `VICTORY_WINDOWS_OWN`'s second sides are sparse. Read once.
pub(crate) fn windows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPARSE_WINDOWS").is_none_or(|v| v != "0"))
}

/// `VICTORY_SPARSE_CARD_ALL=1`: `VICTORY_CARD_ALL`'s second sides in system
/// memory are sparse. Read once.
pub(crate) fn card_all_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| switch("VICTORY_SPARSE_CARD_ALL"))
}

/// `VICTORY_SPARSE_CARD_WINDOWS`: windows given a side in the card's own memory get a
/// reserved buffer whose 64 KiB tiles get card memory only where the window holds bytes
/// other than zeros, is written by the card, or is made dense by shaders' writes. On by
/// default since the s20 test window (with `VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS_YIELD`
/// following it to 0, `crate::cardadmit::settings_from`: -1.62 and -1.73 GiB game private
/// commit in runs 20261202-132446-s20-L2-sparse and -134054-s20-L5-screens against the landing
/// build's 25.21, at no frame cost); `=0` rolls both back. Read once, a launch-time switch
/// (memory ownership cannot change under copies already made). Only on cards with tiled
/// resources tier 2 or more (tiles without memory read as zeros): [`card_windows_ready`].
pub(crate) fn card_windows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPARSE_CARD_WINDOWS").is_none_or(|v| v != "0"))
}

/// [`card_windows_on`] and the card's tiled resources tier is 2 or more (asked once).
pub(crate) fn card_windows_ready(device: &ID3D12Device) -> bool {
    static TIER2: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    card_windows_on()
        && *TIER2.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            // SAFETY: a plain query into a structure of the right size.
            let ok = unsafe {
                device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
            }
            .is_ok();
            let tier2 = ok && options.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0;
            if !tier2 {
                tracing::warn!(tier = options.TiledResourcesTier.0, "VICTORY_SPARSE_CARD_WINDOWS=1 needs tiled resources tier 2; windows on the card are made whole");
            }
            tier2
        })
}

/// `VICTORY_SPARSE_CARD_CLEAR` (on unless `=0`; read once): the tiles [`CARD_POOL`] gives
/// are cleared by the card (a copy of zeros on the copy queue into a scratch reserved buffer they
/// are mapped into first, before they are mapped into the side, all before the mapping call
/// returns: [`Side::map`]), and tiles given back are given again.
///
/// Why: D3D12 makes heaps without `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED` zeroed "almost always",
/// not always: memory the process itself freed may come back as it was, and the pool lets heaps
/// go and makes new ones. A sparse copy trusts its tiles to be zeros where it skips the title's
/// zeros (`Shadow::zero_known`, every sparse copy), so a tile holding old bytes would show them
/// to shaders. With the clear, no tile is trusted: given ones are zeros on the card before
/// anything else the card runs can see them.
///
/// `=0` rolls back to session 7's pool: trust a new heap's zeros, never reuse a tile.
pub(crate) fn card_clear_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SPARSE_CARD_CLEAR").is_none_or(|v| v != "0"))
}

/// Whether any of the four is on (the memory line).
pub(crate) fn any_on() -> bool {
    one_sided_on() || windows_on() || card_all_on() || card_windows_on()
}

/// The least size of a sparse side in bytes: [`LEAST`], or
/// `VICTORY_SPARSE_LEAST_KB` (a multiple of 64, 64 at least). Read once.
pub(crate) fn least() -> u64 {
    static LEAST_BYTES: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *LEAST_BYTES.get_or_init(|| least_of(std::env::var("VICTORY_SPARSE_LEAST_KB").ok().and_then(|v| v.trim().parse().ok())))
}

/// [`least`] for a setting in KiB.
pub(crate) fn least_of(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb >= 64 && kb % 64 == 0 => kb << 10,
        _ => LEAST,
    }
}

/// Whether a side of `size` bytes may be sparse: the switch of its population
/// is on and the size is from [`least`] to below 1 GiB (the compare counts in 32
/// bits).
pub(crate) fn wanted(on: bool, size: u64, least: u64) -> bool {
    on && size >= least && size < 1 << 30
}


/// Since the start, or now: sparse sides alive; their bytes (the address
/// ranges); tiles given (now); the pool's heaps' bytes (now); mapping calls;
/// their microseconds; sides made dense; sides made in all; tiles given in
/// all; mappings that failed.
pub(crate) static STATS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// By [`Kind`]: sides alive, their bytes (the address ranges), tiles given now.
pub(crate) static BY_KIND: [[AtomicU64; 3]; KINDS] = [const { [const { AtomicU64::new(0) }; 3] }; KINDS];

/// The pool's heaps' bytes now: the PC's memory the sparse sides take.
pub(crate) fn pool_bytes() -> u64 {
    STATS[3].load(Ordering::Relaxed)
}

/// Tiles of one heap of [`CARD_POOL`] (16 MiB): smaller than the PC's pool's, as a heap there
/// goes only when none of its tiles is given, so one tile left keeps a whole heap (without reuse,
/// `VICTORY_SPARSE_CARD_CLEAR=0`, its other tiles are lost until then).
const CARD_HEAP_TILES: u32 = 256;

/// [`CARD_POOL`]: its heaps' bytes now (the card's memory the sparse card windows take), and
/// since the start the bytes of tiles given back and never reused (`VICTORY_SPARSE_CARD_CLEAR=0`),
/// heaps let go, bytes the card cleared ([`card_clear_on`]), and bytes of tiles given again.
pub(crate) static CARD_POOL_STATS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// [`CARD_POOL`]'s heaps' bytes now: the card's memory the sparse card windows take.
pub(crate) fn card_pool_bytes() -> u64 {
    CARD_POOL_STATS[0].load(Ordering::Relaxed)
}

/// [`CARD_POOL`]'s heaps' bytes past the tiles given from them: card memory the sparse card
/// windows hold but do not use: free tiles, given again first (with `VICTORY_SPARSE_CARD_CLEAR=0`,
/// stranded until none of the heap's tiles is given). Weighed by the windows' caps
/// (`shadow::window_card_weight`).
pub(crate) fn card_pool_slack() -> u64 {
    card_pool_bytes().saturating_sub(kind_bytes(Kind::CardWindow).1)
}

/// Of sides of `kind` alive: their bytes (the address ranges) and their tiles given, in bytes.
pub(crate) fn kind_bytes(kind: Kind) -> (u64, u64) {
    let b = &BY_KIND[kind as usize];
    (b[1].load(Ordering::Relaxed), b[2].load(Ordering::Relaxed) * TILE as u64)
}

/// A pool heap: write-back, in the PC's memory, with a buffer placed over
/// all of it that the CPU maps (to clear tiles); or (in [`CARD_POOL`]) in the
/// card's memory, with neither.
struct PoolHeap {
    heap: ID3D12Heap,
    _alias: Option<ID3D12Resource>,
    cpu: usize,
    /// Tiles of it given out.
    used: u32,
    /// Its tiles.
    tiles: u32,
    /// In [`CARD_POOL`]: a bit per tile, given before (counts reuse on the memory line).
    given: Option<Box<[u64]>>,
}

#[derive(Default)]
struct Pool {
    heaps: Vec<Option<PoolHeap>>,
    /// Free tiles: (heap, tile). In [`CARD_POOL`] with `VICTORY_SPARSE_CARD_CLEAR=0` only tiles
    /// never given (trusted zeros); with the clear also tiles given back (cleared when given again).
    free: Vec<(u32, u32)>,
    /// In the card's memory ([`CARD_POOL`]).
    card: bool,
}

// SAFETY: the heaps and buffers are free-threaded D3D12 objects; `cpu` is
// the address of a mapping that lives as long as the heap.
unsafe impl Send for Pool {}

static POOL: Mutex<Pool> = Mutex::new(Pool { heaps: Vec::new(), free: Vec::new(), card: false });

/// The pool of [`Kind::CardWindow`]: heaps in the card's memory (`D3D12_HEAP_TYPE_DEFAULT`).
static CARD_POOL: Mutex<Pool> = Mutex::new(Pool { heaps: Vec::new(), free: Vec::new(), card: true });

fn pool() -> std::sync::MutexGuard<'static, Pool> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// The pool of sides of `kind`.
fn pool_for(kind: Kind) -> std::sync::MutexGuard<'static, Pool> {
    if kind == Kind::CardWindow { CARD_POOL.lock().unwrap_or_else(|e| e.into_inner()) } else { pool() }
}

fn buffer_desc(width: u64) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

/// Whether tile `t` of heap `h` in `heaps` was given before ([`PoolHeap::given`]).
fn was_given(heaps: &[Option<PoolHeap>], h: u32, t: u32) -> bool {
    heaps.get(h as usize).and_then(Option::as_ref).and_then(|p| p.given.as_ref()).is_some_and(|g| g[t as usize / 64] & (1 << (t % 64)) != 0)
}

/// Takes `n` tiles out of `free` for which `given` is false, from its end (as [`Pool::take`]
/// takes), keeping the others in their order. Fewer if there are not as many.
pub(crate) fn pick_fresh(free: &mut Vec<(u32, u32)>, n: usize, given: impl Fn(u32, u32) -> bool) -> Vec<(u32, u32)> {
    let mut taken = Vec::with_capacity(n);
    let mut keep = Vec::with_capacity(free.len());
    for &(h, t) in free.iter().rev() {
        if taken.len() < n && !given(h, t) {
            taken.push((h, t));
        } else {
            keep.push((h, t));
        }
    }
    keep.reverse();
    *free = keep;
    taken
}

impl Pool {
    /// A new heap of [`HEAP_TILES`] tiles ([`CARD_HEAP_TILES`] in the card's memory), its
    /// tiles free.
    fn grow(&mut self, device: &ID3D12Device) -> windows::core::Result<()> {
        if self.card {
            return self.grow_card(device);
        }
        let bytes = u64::from(HEAP_TILES) * TILE as u64;
        let properties = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut heap: Option<ID3D12Heap> = None;
        let mut alias: Option<ID3D12Resource> = None;
        let mut cpu = std::ptr::null_mut();
        // SAFETY: plain creation, placement over the whole heap and mapping.
        unsafe {
            device.CreateHeap(
                &D3D12_HEAP_DESC { SizeInBytes: bytes, Properties: properties, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS },
                &mut heap,
            )?;
            let heap = heap.as_ref().ok_or_else(windows::core::Error::empty)?;
            device.CreatePlacedResource(heap, 0, &buffer_desc(bytes), D3D12_RESOURCE_STATE_COMMON, None, &mut alias)?;
            alias.as_ref().ok_or_else(windows::core::Error::empty)?.Map(0, None, Some(&mut cpu))?;
        }
        let (Some(heap), Some(alias)) = (heap, alias) else {
            return Err(windows::core::Error::empty());
        };
        self.place(PoolHeap { heap, _alias: Some(alias), cpu: cpu as usize, used: 0, tiles: HEAP_TILES, given: None });
        STATS[3].fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }

    /// A new heap of [`CARD_HEAP_TILES`] tiles in the card's memory. Made without
    /// `D3D12_HEAP_FLAG_CREATE_NOT_ZEROED`, so D3D12 gives it zeroed almost always; its tiles are
    /// cleared when given all the same ([`card_clear_on`]).
    fn grow_card(&mut self, device: &ID3D12Device) -> windows::core::Result<()> {
        let bytes = u64::from(CARD_HEAP_TILES) * TILE as u64;
        let properties = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe {
            device.CreateHeap(
                &D3D12_HEAP_DESC { SizeInBytes: bytes, Properties: properties, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS },
                &mut heap,
            )?;
        }
        let heap = heap.ok_or_else(windows::core::Error::empty)?;
        crate::host::prioritise_card_window_heap(device, &heap);
        self.place(PoolHeap { heap, _alias: None, cpu: 0, used: 0, tiles: CARD_HEAP_TILES, given: Some(vec![0; CARD_HEAP_TILES.div_ceil(64) as usize].into()) });
        CARD_POOL_STATS[0].fetch_add(bytes, Ordering::Relaxed);
        Ok(())
    }

    /// Puts a new heap in a free slot, its tiles free.
    fn place(&mut self, heap: PoolHeap) {
        let tiles = heap.tiles;
        let slot = self.heaps.iter().position(Option::is_none).unwrap_or_else(|| {
            self.heaps.push(None);
            self.heaps.len() - 1
        });
        self.heaps[slot] = Some(heap);
        // Taken from the end: tile 0 first.
        self.free.extend((0..tiles).rev().map(|t| (slot as u32, t)));
    }

    /// `n` tiles, zeros: cleared through the CPU mapping; in the card's memory cleared by the
    /// card in a scratch buffer before the side maps them ([`Side::map`], [`clear_card_tiles`]), or (`VICTORY_SPARSE_CARD_CLEAR=0`) never given
    /// before.
    ///
    /// `fresh`: only tiles never given before (the card's pool when its clear could not be set up
    /// for this call, review F3): new heaps are zeroed by D3D12 as with `VICTORY_SPARSE_CARD_CLEAR=0`.
    fn take(&mut self, device: &ID3D12Device, n: usize, fresh: bool) -> windows::core::Result<Vec<(u32, u32)>> {
        let taken = if fresh && self.card {
            while self.free.iter().filter(|&&(h, t)| !self.was_given(h, t)).count() < n {
                self.grow(device)?;
            }
            let heaps = &self.heaps;
            pick_fresh(&mut self.free, n, |h, t| was_given(heaps, h, t))
        } else {
            while self.free.len() < n {
                self.grow(device)?;
            }
            self.free.split_off(self.free.len() - n)
        };
        for &(h, t) in &taken {
            let heap = self.heaps[h as usize].as_mut().expect("a free tile's heap stands");
            heap.used += 1;
            if self.card && heap.given.as_ref().is_some_and(|g| g[t as usize / 64] & (1 << (t % 64)) != 0) {
                CARD_POOL_STATS[4].fetch_add(TILE as u64, Ordering::Relaxed);
            }
            if heap.cpu != 0 {
                // SAFETY: inside the heap's mapping; the tile is free, so nothing
                // the card runs holds it (the buffer that last had it is gone).
                unsafe { std::ptr::write_bytes((heap.cpu + t as usize * TILE) as *mut u8, 0, TILE) };
            }
        }
        Ok(taken)
    }

    /// Whether tile `t` of heap `h` was given before ([`PoolHeap::given`]).
    fn was_given(&self, h: u32, t: u32) -> bool {
        was_given(&self.heaps, h, t)
    }

    /// Tiles back; a heap none of whose tiles is given goes, while another
    /// heap has free tiles. In the card's memory with `VICTORY_SPARSE_CARD_CLEAR=0` a tile given
    /// back is never given again (it is not zeros), and a heap goes as soon as none of its tiles
    /// is given; with the clear, as in the PC's pool.
    fn give(&mut self, tiles: &[(u32, u32)]) {
        if self.card && !card_clear_on() {
            self.give_card(tiles);
            return;
        }
        if self.card {
            for &(h, t) in tiles {
                if let Some(given) = self.heaps[h as usize].as_mut().and_then(|p| p.given.as_mut()) {
                    given[t as usize / 64] |= 1 << (t % 64);
                }
            }
        }
        for &(h, t) in tiles {
            if let Some(heap) = self.heaps[h as usize].as_mut() {
                heap.used -= 1;
            }
            self.free.push((h, t));
        }
        let standing = self.heaps.iter().filter(|h| h.is_some()).count();
        let empty: Vec<u32> = (0..self.heaps.len() as u32).filter(|&h| self.heaps[h as usize].as_ref().is_some_and(|p| p.used == 0)).collect();
        let mut keep_one = standing == empty.len();
        for h in empty {
            if keep_one {
                keep_one = false;
                continue;
            }
            let gone = self.heaps[h as usize].take().map_or(0, |p| u64::from(p.tiles) * TILE as u64);
            self.free.retain(|&(x, _)| x != h);
            if self.card {
                CARD_POOL_STATS[0].fetch_sub(gone, Ordering::Relaxed);
                CARD_POOL_STATS[2].fetch_add(1, Ordering::Relaxed);
            } else {
                STATS[3].fetch_sub(gone, Ordering::Relaxed);
            }
        }
    }

    /// [`Pool::give`] in the card's memory.
    fn give_card(&mut self, tiles: &[(u32, u32)]) {
        let mut empty = Vec::new();
        for &(h, _) in tiles {
            if let Some(heap) = self.heaps[h as usize].as_mut() {
                heap.used -= 1;
                if heap.used == 0 {
                    empty.push(h);
                }
            }
        }
        CARD_POOL_STATS[1].fetch_add(tiles.len() as u64 * TILE as u64, Ordering::Relaxed);
        empty.sort_unstable();
        empty.dedup();
        for h in empty {
            // (A heap that had a tile given has none given now: whatever it holds is either
            // never given or given back, and nothing the card runs maps it.)
            if let Some(heap) = self.heaps[h as usize].take() {
                self.free.retain(|&(x, _)| x != h);
                CARD_POOL_STATS[0].fetch_sub(u64::from(heap.tiles) * TILE as u64, Ordering::Relaxed);
                CARD_POOL_STATS[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

/// The tiles a reserved buffer holds; given back when it is destroyed. And
/// its side, for [`side_of`].
struct Held {
    tiles: Mutex<Vec<(u32, u32)>>,
    side: std::sync::OnceLock<std::sync::Weak<Side>>,
    kind: Kind,
}

/// A copy's sparse side: the reserved buffer, and which of its tiles have
/// memory.
pub(crate) struct Side {
    resource: ID3D12Resource,
    kind: Kind,
    tiles: u32,
    /// A bit per tile: given memory.
    mapped: Box<[AtomicU64]>,
    /// Every tile has memory.
    dense: AtomicBool,
    /// Its copy had its first send (`shadow::Shadow::sparse_ready`): from then on a card window
    /// may be weighed by its tiles (`VICTORY_SPARSE_CARD_WEIGH_TILES`).
    settled: AtomicBool,
    held: Arc<Held>,
    /// One mapping at a time for this side.
    lock: Mutex<()>,
}

impl Side {
    #[cfg(test)]
    pub(crate) fn tiles(&self) -> u32 {
        self.tiles
    }

    pub(crate) fn is_mapped(&self, tile: u32) -> bool {
        self.mapped[tile as usize / 64].load(Ordering::Acquire) & (1 << (tile % 64)) != 0
    }

    pub(crate) fn is_dense(&self) -> bool {
        self.dense.load(Ordering::Acquire)
    }

    pub(crate) fn kind(&self) -> Kind {
        self.kind
    }

    /// Marks the side settled ([`Side::settled`]); true the first time only.
    pub(crate) fn settle(&self) -> bool {
        !self.settled.swap(true, Ordering::AcqRel)
    }

    /// Whether [`Side::settle`] was called.
    pub(crate) fn settled(&self) -> bool {
        self.settled.load(Ordering::Acquire)
    }

    /// Tiles given memory now.
    pub(crate) fn mapped_tiles(&self) -> u32 {
        self.mapped.iter().map(|w| w.load(Ordering::Relaxed).count_ones()).sum()
    }

    /// Gives memory to those of `tiles` that have none, and
    /// waits until the card has the mapping.
    ///
    /// In [`CARD_POOL`] with [`card_clear_on`]: the tiles are first mapped into a reserved buffer
    /// of this call's own (`scratch`) and cleared there by the card, and only then mapped into
    /// this side, all on the copy queue in that order and in one wait. So nothing the card runs
    /// on this side (a submission still reading a tile that had no memory, as zeros) can see a
    /// tile before it is zeros.
    pub(crate) fn map(&self, tiles: &[u32]) -> windows::core::Result<()> {
        let _one = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut want: Vec<u32> = tiles.iter().copied().filter(|&t| t < self.tiles && !self.is_mapped(t)).collect();
        // (Sorted: a tile asked twice out of order would take two of the pool's.)
        want.sort_unstable();
        want.dedup();
        if want.is_empty() {
            return Ok(());
        }
        let host = crate::host::host().ok_or_else(windows::core::Error::empty)?;
        let began = std::time::Instant::now();
        let clear = self.kind == Kind::CardWindow && card_clear_on();
        // Made before any tile is taken. If the clear cannot be set up, this call takes only
        // tiles never given (zeroed by D3D12 as with the clear off) instead of failing (review F3).
        let scratch = if clear {
            match ensure_clear(&host.device).and_then(|()| scratch_for(&host.device, want.len() as u32)) {
                Ok(scratch) => Some(scratch),
                Err(error) => {
                    static SAID: AtomicBool = AtomicBool::new(false);
                    if !SAID.swap(true, Ordering::Relaxed) {
                        tracing::warn!(%error, tiles = want.len(), "no clear for the card pool's tiles; this mapping takes only tiles never given");
                    }
                    None
                }
            }
        } else {
            None
        };
        let fresh = clear && scratch.is_none();
        let (taken, heaps) = {
            let mut pool = pool_for(self.kind);
            let taken = pool.take(&host.device, want.len(), fresh)?;
            let heaps: Vec<Option<ID3D12Heap>> = pool.heaps.iter().map(|h| h.as_ref().map(|h| h.heap.clone())).collect();
            (taken, heaps)
        };
        // Held from now on: given back with the buffer even if the mapping fails.
        self.held.tiles.lock().unwrap_or_else(|e| e.into_inner()).extend_from_slice(&taken);
        STATS[2].fetch_add(taken.len() as u64, Ordering::Relaxed);
        BY_KIND[self.kind as usize][2].fetch_add(taken.len() as u64, Ordering::Relaxed);
        // One call per heap: its tiles' coordinates and the heap's tiles.
        let mut by_heap: std::collections::BTreeMap<u32, (Vec<D3D12_TILED_RESOURCE_COORDINATE>, Vec<u32>)> = Default::default();
        for (&tile, &(h, t)) in want.iter().zip(&taken) {
            let entry = by_heap.entry(h).or_default();
            entry.0.push(D3D12_TILED_RESOURCE_COORDINATE { X: tile, Y: 0, Z: 0, Subresource: 0 });
            entry.1.push(t);
        }
        // The same tiles at 0, 1, ... of the scratch buffer.
        let mut scratch_by_heap: std::collections::BTreeMap<u32, (Vec<D3D12_TILED_RESOURCE_COORDINATE>, Vec<u32>)> = Default::default();
        if scratch.is_some() {
            for (i, &(h, t)) in taken.iter().enumerate() {
                let entry = scratch_by_heap.entry(h).or_default();
                entry.0.push(D3D12_TILED_RESOURCE_COORDINATE { X: i as u32, Y: 0, Z: 0, Subresource: 0 });
                entry.1.push(t);
            }
        }
        let mut cleared: windows::core::Result<()> = Ok(());
        crate::host::with_copy_queue_sync(&host.device, |queue| {
            if let Some(scratch) = &scratch {
                update_tile_mappings(queue, scratch, &scratch_by_heap, &heaps);
                // After the scratch mappings and before this side's, on the same queue.
                cleared = clear_card_tiles(queue, scratch, taken.len() as u32);
                if cleared.is_err() {
                    unmap_scratch(queue, scratch, taken.len() as u32);
                    return;
                }
            }
            update_tile_mappings(queue, &self.resource, &by_heap, &heaps);
            if let Some(scratch) = &scratch {
                // After the side's mapping (the tiles keep their memory there), before the wait.
                unmap_scratch(queue, scratch, taken.len() as u32);
            }
        })
        .and(cleared)
        .inspect_err(|_| {
            STATS[9].fetch_add(1, Ordering::Relaxed);
        })?;
        for &t in &want {
            self.mapped[t as usize / 64].fetch_or(1 << (t % 64), Ordering::Release);
        }
        if self.mapped_tiles() == self.tiles {
            self.dense.store(true, Ordering::Release);
        }
        STATS[8].fetch_add(want.len() as u64, Ordering::Relaxed);
        let calls = STATS[4].fetch_add(1, Ordering::Relaxed) + 1;
        STATS[5].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
        if calls == 1 || calls.is_multiple_of(500) {
            log_line();
        }
        Ok(())
    }

    /// Gives memory to the tiles that hold offsets `[from, to)`.
    pub(crate) fn map_range(&self, from: usize, to: usize) -> windows::core::Result<()> {
        if from >= to || self.is_dense() {
            return Ok(());
        }
        let tiles: Vec<u32> = (from / TILE..to.div_ceil(TILE)).map(|t| t as u32).filter(|&t| !self.is_mapped(t)).collect();
        self.map(&tiles)
    }

    /// Gives memory to every tile: shaders may store anywhere in the copy.
    pub(crate) fn make_dense(&self) -> windows::core::Result<()> {
        if self.is_dense() {
            return Ok(());
        }
        let tiles: Vec<u32> = (0..self.tiles).filter(|&t| !self.is_mapped(t)).collect();
        self.map(&tiles)?;
        if STATS[6].fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::info!(tiles = self.tiles, kind = ?self.kind, "a sparse host copy was given memory in every tile (shaders may write it)");
        }
        Ok(())
    }

    /// Of `[from, to)`, the tiles without memory where `read` (bytes of the
    /// copy at an offset) finds anything but zeros; given memory.
    pub(crate) fn map_nonzero(&self, ranges: &[(usize, usize)], mut read: impl FnMut(usize, &mut [u8])) -> windows::core::Result<()> {
        if self.is_dense() {
            return Ok(());
        }
        thread_local! {
            static LOOK: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
        }
        let mut want: Vec<u32> = Vec::new();
        LOOK.with_borrow_mut(|look| {
            look.resize(TILE, 0);
            for &(from, to) in ranges {
                for tile in from / TILE..to.div_ceil(TILE) {
                    let t = tile as u32;
                    if t >= self.tiles || self.is_mapped(t) || want.last() == Some(&t) {
                        continue;
                    }
                    let (a, b) = (from.max(tile * TILE), to.min((tile + 1) * TILE));
                    read(a, &mut look[..b - a]);
                    if !all_zero(&look[..b - a]) {
                        want.push(t);
                    }
                }
            }
        });
        self.map(&want)
    }
}

/// Runs of consecutive tiles in `tiles` (ascending, no repeats; in order otherwise), at most
/// `most` tiles each: (first tile, tiles).
pub(crate) fn tile_runs(tiles: &[u32], most: u32) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for &t in tiles {
        match runs.last_mut() {
            Some((first, n)) if *first + *n == t && *n < most => *n += 1,
            _ => runs.push((t, 1)),
        }
    }
    runs
}

/// On the copy queue `queue`: maps into `resource`, by heap, the coordinates of `by_heap` to that
/// heap's tiles (one tile each), one call per heap.
fn update_tile_mappings(
    queue: &ID3D12CommandQueue,
    resource: &ID3D12Resource,
    by_heap: &std::collections::BTreeMap<u32, (Vec<D3D12_TILED_RESOURCE_COORDINATE>, Vec<u32>)>,
    heaps: &[Option<ID3D12Heap>],
) {
    for (h, (coordinates, starts)) in by_heap {
        let Some(heap) = heaps[*h as usize].as_ref() else { continue };
        let n = coordinates.len();
        let sizes = vec![D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), ..Default::default() }; n];
        let flags = vec![D3D12_TILE_RANGE_FLAG_NONE; n];
        let counts = vec![1u32; n];
        // SAFETY: a live reserved buffer and heap; `n` regions of one
        // tile inside the buffer and `n` ranges of one tile inside the
        // heap, in arrays that live through the call.
        unsafe {
            queue.UpdateTileMappings(
                resource,
                n as u32,
                Some(coordinates.as_ptr()),
                Some(sizes.as_ptr()),
                heap,
                n as u32,
                Some(flags.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}

/// Tiles of zeros [`clear_card_tiles`] copies at once.
const CLEAR_TILES: u32 = 16;

/// [`clear_card_tiles`]'s list and its sources of zeros, made once ([`ensure_clear`]): an upload
/// buffer of [`CLEAR_TILES`] tiles the CPU wrote zeros into, and a buffer of as many in the card's
/// memory that the first list fills from it, so later clears copy within the card. Used only
/// under the copy queue's lock ([`crate::host::with_copy_queue_sync`]), which waits for each use
/// before the next.
struct Clear {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    zeros: ID3D12Resource,
    card_zeros: ID3D12Resource,
    /// `card_zeros` was filled by a list already run.
    filled: bool,
    /// The reserved buffer [`Side::map`] clears tiles in ([`scratch_for`]), and its tiles.
    scratch: Option<ID3D12Resource>,
    scratch_tiles: u32,
}

// SAFETY: free-threaded D3D12 objects, used under `CLEAR`'s lock.
unsafe impl Send for Clear {}

static CLEAR: Mutex<Option<Clear>> = Mutex::new(None);

/// Makes [`CLEAR`]'s objects if not made yet.
fn ensure_clear(device: &ID3D12Device) -> windows::core::Result<()> {
    let mut clear = CLEAR.lock().unwrap_or_else(|e| e.into_inner());
    if clear.is_some() {
        return Ok(());
    }
    let width = u64::from(CLEAR_TILES) * TILE as u64;
    let mut desc = buffer_desc(width);
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    let committed = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)?;
        }
        made.ok_or_else(windows::core::Error::empty)
    };
    let zeros = committed(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let card_zeros = committed(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)?;
    // SAFETY: the upload buffer is mapped and written within its size; plain creation.
    unsafe {
        let mut cpu = std::ptr::null_mut();
        zeros.Map(0, None, Some(&mut cpu))?;
        std::ptr::write_bytes(cpu.cast::<u8>(), 0, width as usize);
        zeros.Unmap(0, None);
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
        list.Close()?;
        *clear = Some(Clear { allocator, list, zeros, card_zeros, filled: false, scratch: None, scratch_tiles: 0 });
    }
    Ok(())
}

/// Tiles [`scratch_for`] makes its buffer with at least.
const SCRATCH_TILES_MIN: u32 = 256;

/// [`CLEAR`]'s reserved buffer of at least `n` tiles that [`Side::map`] clears tiles in, made once
/// and only grown (review F4): a call no longer makes and destroys one, nor can fail making it once
/// it stands. Each use maps its tiles back to null inside the same copy-queue wait
/// ([`unmap_scratch`]), so it never keeps a mapping into a pool heap that may go. A buffer it
/// replaces is held by any call still using it ([`ID3D12Resource`] counts its references).
fn scratch_for(device: &ID3D12Device, n: u32) -> windows::core::Result<ID3D12Resource> {
    let mut clear = CLEAR.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = clear.as_mut() else { return Err(windows::core::Error::empty()) };
    if c.scratch.is_none() || c.scratch_tiles < n {
        let tiles = scratch_tiles_for(n);
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device.CreateReservedResource(&buffer_desc(u64::from(tiles) * TILE as u64), D3D12_RESOURCE_STATE_COMMON, None, &mut made)?;
        }
        c.scratch = Some(made.ok_or_else(windows::core::Error::empty)?);
        c.scratch_tiles = tiles;
    }
    c.scratch.clone().ok_or_else(windows::core::Error::empty)
}

/// The tiles of a scratch buffer that holds `n`: at least [`SCRATCH_TILES_MIN`], a power of two,
/// so a run's growing calls remake it a few times only.
pub(crate) fn scratch_tiles_for(n: u32) -> u32 {
    n.max(SCRATCH_TILES_MIN).checked_next_power_of_two().unwrap_or(n)
}

/// On the copy queue `queue`, inside the same wait as the mapping and clear: tiles `[0, tiles)` of
/// `scratch` back to no memory.
fn unmap_scratch(queue: &ID3D12CommandQueue, scratch: &ID3D12Resource, tiles: u32) {
    if tiles == 0 {
        return;
    }
    let coordinate = D3D12_TILED_RESOURCE_COORDINATE::default();
    let region = D3D12_TILE_REGION_SIZE { NumTiles: tiles, UseBox: false.into(), ..Default::default() };
    let flag = D3D12_TILE_RANGE_FLAG_NULL;
    let start = 0u32;
    let count = tiles;
    // SAFETY: a live reserved buffer of at least `tiles` tiles; one region and one null range of
    // `tiles` tiles, in locals that live through the call.
    unsafe {
        queue.UpdateTileMappings(
            scratch,
            1,
            Some(&raw const coordinate),
            Some(&raw const region),
            None::<&ID3D12Heap>,
            1,
            Some(&raw const flag),
            Some(&raw const start),
            Some(&raw const count),
            D3D12_TILE_MAPPING_FLAG_NONE,
        );
    }
}

/// On the copy queue `queue` (inside [`crate::host::with_copy_queue_sync`], after the tiles'
/// mappings into `scratch`): copies zeros over its first `tiles` tiles, so tiles from
/// [`CARD_POOL`] read zeros whatever their heap held ([`card_clear_on`]). Buffers go from the
/// common state to a copy's source or destination and back by themselves (on a copy queue).
/// The first list fills the card's buffer of zeros and copies from the upload one; later lists
/// copy from the card's.
fn clear_card_tiles(queue: &ID3D12CommandQueue, scratch: &ID3D12Resource, tiles: u32) -> windows::core::Result<()> {
    let mut clear = CLEAR.lock().unwrap_or_else(|e| e.into_inner());
    let Some(c) = clear.as_mut() else { return Err(windows::core::Error::empty()) };
    let width = u64::from(CLEAR_TILES) * TILE as u64;
    // SAFETY: live buffers, copies within their sizes; the list and allocator are reset only once
    // their last use was waited for (the queue's lock and wait).
    unsafe {
        c.allocator.Reset()?;
        c.list.Reset(&c.allocator, None)?;
        let source = if c.filled {
            &c.card_zeros
        } else {
            c.list.CopyBufferRegion(&c.card_zeros, 0, &c.zeros, 0, width);
            &c.zeros
        };
        let mut bytes = 0u64;
        for (first, n) in tile_runs(&(0..tiles).collect::<Vec<u32>>(), CLEAR_TILES) {
            let len = u64::from(n) * TILE as u64;
            c.list.CopyBufferRegion(scratch, u64::from(first) * TILE as u64, source, 0, len);
            bytes += len;
        }
        c.list.Close()?;
        queue.ExecuteCommandLists(&[Some(c.list.cast()?)]);
        c.filled = true;
        CARD_POOL_STATS[3].fetch_add(bytes, Ordering::Relaxed);
    }
    Ok(())
}

/// Whether `bytes` are all zeros.
pub(crate) fn all_zero(bytes: &[u8]) -> bool {
    let (head, words, tail) = {
        // SAFETY: u64 has no invalid bit patterns; the middle is aligned.
        unsafe { bytes.align_to::<u64>() }
    };
    head.iter().all(|&b| b == 0) && words.iter().fold(0, |acc, &w| acc | w) == 0 && tail.iter().all(|&b| b == 0)
}

/// A reserved buffer of `size` bytes with no memory yet, and its side.
pub(crate) fn make(device: &ID3D12Device, size: u64, kind: Kind) -> Option<(ID3D12Resource, Arc<Side>)> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    let ok = unsafe { device.CreateReservedResource(&buffer_desc(size.max(1)), D3D12_RESOURCE_STATE_COMMON, None, &mut made) };
    if let Err(error) = ok {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            tracing::warn!(%error, size, "no reserved buffer for a sparse host copy; it is made as before");
        }
        return None;
    }
    let resource = made?;
    let tiles = size.div_ceil(TILE as u64).max(1) as u32;
    let held = Arc::new(Held { tiles: Mutex::new(Vec::new()), side: std::sync::OnceLock::new(), kind });
    give_back_when_gone(&resource, held.clone(), size);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    STATS[1].fetch_add(size, Ordering::Relaxed);
    STATS[7].fetch_add(1, Ordering::Relaxed);
    BY_KIND[kind as usize][0].fetch_add(1, Ordering::Relaxed);
    BY_KIND[kind as usize][1].fetch_add(size, Ordering::Relaxed);
    let side = Side {
        resource: resource.clone(),
        kind,
        tiles,
        mapped: (0..tiles.div_ceil(64)).map(|_| AtomicU64::new(0)).collect(),
        dense: AtomicBool::new(false),
        settled: AtomicBool::new(false),
        held: held.clone(),
        lock: Mutex::new(()),
    };
    let side = Arc::new(side);
    let _ = held.side.set(Arc::downgrade(&side));
    Some((resource, side))
}

thread_local! {
    /// The side [`make_handed`] made last on this thread, until [`side_of`] takes it.
    static HANDED: std::cell::RefCell<Option<Arc<Side>>> = const { std::cell::RefCell::new(None) };
}

/// [`make`] for a caller that hands on only the buffer (`shadow::card_for`,
/// `shadow::window_card_for`, `shadow::window_room_for`): the side is kept on this thread
/// until [`side_of`] asks for it with the buffer (`shadow::buffer_sides_fresh`, on the same
/// thread, right after). Without that, nothing would hold the side ([`Held`] holds it
/// weakly, as the side holds the buffer), and the copy would get the reserved buffer with no
/// side: no tile ever given memory, every read zeros.
pub(crate) fn make_handed(device: &ID3D12Device, size: u64, kind: Kind) -> Option<ID3D12Resource> {
    let (resource, side) = make(device, size, kind)?;
    // (A side handed before and never asked for is let go here.)
    HANDED.with_borrow_mut(|h| *h = Some(side));
    Some(resource)
}

/// The side of a reserved buffer [`make`] made, while the side is alive, or the one
/// [`make_handed`] made for it on this thread: for a caller that was handed only the buffer
/// (`shadow::card_for`, `shadow::window_card_for` and `shadow::window_room_for` give the card
/// side as a buffer).
pub(crate) fn side_of(resource: &ID3D12Resource) -> Option<Arc<Side>> {
    let handed = HANDED.with_borrow_mut(|h| {
        if h.as_ref().is_some_and(|s| s.resource.as_raw() == resource.as_raw()) { h.take() } else { None }
    });
    if handed.is_some() {
        return handed;
    }
    let mut object: *mut c_void = std::ptr::null_mut();
    let mut size = size_of::<*mut c_void>() as u32;
    // SAFETY: asks for the interface set by `give_back_when_gone` under KEY: D3D12 writes its
    // pointer with a reference added, which `from_raw` takes over and drops at the end.
    unsafe {
        resource.GetPrivateData(&KEY, &mut size, Some((&raw mut object).cast())).ok()?;
        if object.is_null() || size as usize != size_of::<*mut c_void>() {
            return None;
        }
        let object = IUnknown::from_raw(object);
        // Only ours are set under KEY: a `Release`.
        let release = &*object.as_raw().cast::<Release>();
        release.held.side.get().and_then(std::sync::Weak::upgrade)
    }
}

/// The memory line: sides alive and their bytes, tiles given, the pool; and
/// by population.
pub(crate) fn log_line() {
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Ordering::Relaxed)).collect();
    let k = |kind: Kind| {
        let b = &BY_KIND[kind as usize];
        let [n, bytes, tiles] = [0, 1, 2].map(|i| b[i].load(Ordering::Relaxed));
        format!("{n} of {} MB with {} MB given", bytes >> 20, (tiles * TILE as u64) >> 20)
    };
    let card = CARD_POOL_STATS.each_ref().map(|c| c.load(Ordering::Relaxed));
    tracing::info!(
        "sparse host copies (VICTORY_SPARSE_ONE_SIDED/_WINDOWS/_CARD_ALL): {} alive of {} MB, {} MB of them given memory ({} tiles); the pool's heaps {} MB; \
         title buffers {}, windows {}, windows' second sides {}, CARD_ALL's second sides {}; \
         since the start {} made, {} made dense, {} mapping calls in {} ms ({} failed), {} tiles given; \
         card windows (VICTORY_SPARSE_CARD_WINDOWS) {}, their heaps in the card's memory {} MB, {} MB given back and never reused, {} heaps let go, \
         {} MB cleared by the card (VICTORY_SPARSE_CARD_CLEAR), {} MB of tiles given again",
        s[0],
        s[1] >> 20,
        (s[2] * TILE as u64) >> 20,
        s[2],
        s[3] >> 20,
        k(Kind::OneSided),
        k(Kind::Window),
        k(Kind::WindowOwn),
        k(Kind::CardAll),
        s[7],
        s[6],
        s[4],
        s[5] / 1000,
        s[9],
        s[8],
        k(Kind::CardWindow),
        card[0] >> 20,
        card[1] >> 20,
        card[2],
        card[3] >> 20,
        card[4] >> 20
    );
}

/// The private data of a reserved buffer of ours ([`Release`]).
const KEY: GUID = GUID::from_u128(0x2c1d6a52_8e3b_4f0c_9d71_5b8a4e2f61c3);

/// An object the reserved buffer holds and releases when it is destroyed:
/// its tiles go back to the pool then.
#[repr(C)]
struct Release {
    methods: &'static [*const (); 3],
    references: AtomicU32,
    held: Arc<Held>,
    size: u64,
}

struct Methods([*const (); 3]);
// SAFETY: function addresses only.
unsafe impl Sync for Methods {}

static RELEASE: Methods = Methods([query as *const (), add_ref as *const (), release as *const ()]);

fn give_back_when_gone(resource: &ID3D12Resource, held: Arc<Held>, size: u64) {
    let made = Box::into_raw(Box::new(Release { methods: &RELEASE.0, references: AtomicU32::new(1), held, size }));
    // SAFETY: a COM object of ours with one reference, which this takes and
    // drops at the end; the buffer takes its own.
    unsafe {
        let object = IUnknown::from_raw(made.cast());
        if resource.SetPrivateDataInterface(&KEY, &object).is_err() {
            // Never given back: the tiles stay taken, none is reused under a
            // buffer that may be alive.
            std::mem::forget(object);
        }
    }
}

unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
    // SAFETY: COM's arguments.
    unsafe {
        if out.is_null() {
            return HRESULT(0x8000_4003_u32 as i32);
        }
        if iid.as_ref().is_some_and(|iid| *iid == IUnknown::IID) {
            add_ref(this);
            *out = this;
            return HRESULT(0);
        }
        *out = std::ptr::null_mut();
    }
    HRESULT(0x8000_4002_u32 as i32)
}

unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
    // SAFETY: one of ours, alive while a reference to it is.
    unsafe { (*this.cast::<Release>()).references.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn release(this: *mut c_void) -> u32 {
    // SAFETY: as above; the last reference frees the box it was made as.
    unsafe {
        let left = (*this.cast::<Release>()).references.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            let gone = Box::from_raw(this.cast::<Release>());
            let tiles = std::mem::take(&mut *gone.held.tiles.lock().unwrap_or_else(|e| e.into_inner()));
            STATS[0].fetch_sub(1, Ordering::Relaxed);
            STATS[1].fetch_sub(gone.size, Ordering::Relaxed);
            STATS[2].fetch_sub(tiles.len() as u64, Ordering::Relaxed);
            let by = &BY_KIND[gone.held.kind as usize];
            by[0].fetch_sub(1, Ordering::Relaxed);
            by[1].fetch_sub(gone.size, Ordering::Relaxed);
            by[2].fetch_sub(tiles.len() as u64, Ordering::Relaxed);
            pool_for(gone.held.kind).give(&tiles);
        }
        left
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const TILE: u64 = 64 << 10;

    pub(crate) fn state() -> (u64, u64, u64) {
        // SAFETY: plain queries into zeroed structures of the right size.
        unsafe {
            let mut m: MEMORYSTATUSEX = std::mem::zeroed();
            m.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
            GlobalMemoryStatusEx(&mut m);
            let mut c: PROCESS_MEMORY_COUNTERS = std::mem::zeroed();
            c.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb);
            (m.ullAvailPhys, c.WorkingSetSize as u64, c.PagefileUsage as u64)
        }
    }

    pub(crate) fn say(what: &str, was: (u64, u64, u64), now: (u64, u64, u64)) {
        let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
        eprintln!(
            "{what}: available physical {:+.0} MiB, working set {:+.0} MiB, private commit {:+.0} MiB",
            mib(now.0) - mib(was.0),
            mib(now.1) - mib(was.1),
            mib(now.2) - mib(was.2)
        );
    }

    fn buffer_desc(width: u64, flags: D3D12_RESOURCE_FLAGS, layout: D3D12_TEXTURE_LAYOUT) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: width,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: layout,
            Flags: flags,
            ..Default::default()
        }
    }

    /// A direct queue of the test's own, a list, and a fence it waits on.
    pub(crate) struct Rig {
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        value: u64,
    }

    impl Rig {
        pub(crate) fn new(device: &ID3D12Device) -> Self {
            // SAFETY: plain creation.
            unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() })
                    .expect("a queue");
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
                let list: ID3D12GraphicsCommandList =
                    device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("a list");
                list.Close().expect("closed");
                let fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("a fence");
                Self { queue, allocator, list, fence, value: 0 }
            }
        }

        pub(crate) fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
            // SAFETY: the rig's own objects; the previous run was waited for.
            unsafe {
                self.allocator.Reset().expect("reset");
                self.list.Reset(&self.allocator, None).expect("reset");
                record(&self.list);
                self.list.Close().expect("closed");
                self.queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&self.list).expect("a list"))]);
                self.wait();
            }
        }

        fn wait(&mut self) {
            self.value += 1;
            // SAFETY: the rig's own queue and fence.
            unsafe {
                self.queue.Signal(&self.fence, self.value).expect("signal");
                while self.fence.GetCompletedValue() < self.value {
                    std::thread::yield_now();
                }
            }
        }
    }

    pub(crate) fn committed(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, width: u64, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &buffer_desc(width, D3D12_RESOURCE_FLAG_NONE, D3D12_TEXTURE_LAYOUT_ROW_MAJOR),
                    state,
                    None,
                    &mut made,
                )
                .expect("a buffer");
        }
        made.expect("a buffer")
    }

    fn removed(device: &ID3D12Device) -> String {
        // SAFETY: a plain query.
        match unsafe { device.GetDeviceRemovedReason() } {
            Ok(()) => "the device stands".to_owned(),
            Err(e) => format!("THE DEVICE WAS REMOVED: {e}"),
        }
    }

    /// `VICTORY_SPARSE_CARD_WINDOWS`'s pool and hand-off, on the card (the switch itself is not
    /// needed: [`super::make_handed`] makes the side whatever it says): the side is found from
    /// the buffer alone, its tiles come from a heap in the card's memory, and when the buffer
    /// goes its tiles go back (with `VICTORY_SPARSE_CARD_CLEAR=0`, the heap goes too, its tiles
    /// never reused).
    #[test]
    #[ignore = "needs the card; run by hand"]
    fn card_window_pool_and_hand_off() {
        use super::{CARD_POOL_STATS, Kind, card_pool_bytes, kind_bytes, make_handed, side_of};
        use std::sync::atomic::Ordering::Relaxed;
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device");
            return;
        };
        let (pool_was, given_was, gone_was) = (card_pool_bytes(), kind_bytes(Kind::CardWindow).1, CARD_POOL_STATS[2].load(Relaxed));
        let size = 4 * super::TILE as u64 + 100;
        let buffer = make_handed(&host.device, size, Kind::CardWindow).expect("a reserved buffer");
        let side = side_of(&buffer).expect("the handed side");
        assert_eq!(side.kind(), Kind::CardWindow);
        assert_eq!(side.tiles(), 5);
        // Found again while the side lives (weakly), not handed twice.
        assert!(std::sync::Arc::ptr_eq(&side_of(&buffer).expect("the side"), &side));
        side.map(&[0, 3, 3, 4]).expect("mapped");
        assert!(side.is_mapped(0) && !side.is_mapped(1) && side.is_mapped(3) && side.is_mapped(4));
        assert_eq!(kind_bytes(Kind::CardWindow).1 - given_was, 3 * super::TILE as u64);
        assert!(card_pool_bytes() >= pool_was, "a heap in the card's memory");
        side.make_dense().expect("dense");
        assert!(side.is_dense());
        drop(side);
        drop(buffer);
        assert_eq!(kind_bytes(Kind::CardWindow).1, given_was);
        if !super::card_clear_on() {
            assert!(CARD_POOL_STATS[2].load(Relaxed) > gone_was, "the heap went with its last tile");
        }
        eprintln!("card pool: {} MB now, {} MB given back since the start", card_pool_bytes() >> 20, CARD_POOL_STATS[1].load(Relaxed) >> 20);
    }

    /// `VICTORY_SPARSE_CARD_CLEAR` (on by default), on the card: a tile of [`super::CARD_POOL`]
    /// written through one reserved buffer, given back with it and given again to another, reads
    /// zeros there.
    #[test]
    #[ignore = "needs the card; run by hand"]
    fn card_window_tiles_cleared_when_given_again() {
        use super::{CARD_POOL_STATS, Kind, TILE, card_clear_on, make};
        use std::sync::atomic::Ordering::Relaxed;
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device");
            return;
        };
        if !card_clear_on() {
            eprintln!("VICTORY_SPARSE_CARD_CLEAR=0: tiles are never given again");
            return;
        }
        let device = &host.device;
        let mut rig = Rig::new(device);
        let upload = committed(device, D3D12_HEAP_TYPE_UPLOAD, TILE as u64, D3D12_RESOURCE_STATE_GENERIC_READ);
        let readback = committed(device, D3D12_HEAP_TYPE_READBACK, TILE as u64, D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: the upload buffer is mapped and written within its size.
        unsafe {
            let mut cpu = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut cpu)).expect("mapped");
            std::ptr::write_bytes(cpu.cast::<u8>(), 0xab, TILE);
            upload.Unmap(0, None);
        }
        let (first, side) = make(device, TILE as u64, Kind::CardWindow).expect("a reserved buffer");
        side.map(&[0]).expect("mapped");
        // SAFETY: live buffers of the right sizes; the rig waits.
        rig.run(|list| unsafe { list.CopyBufferRegion(&first, 0, &upload, 0, TILE as u64) });
        drop(side);
        drop(first);
        let (cleared, reused) = (CARD_POOL_STATS[3].load(Relaxed), CARD_POOL_STATS[4].load(Relaxed));
        let (second, side) = make(device, TILE as u64, Kind::CardWindow).expect("a reserved buffer");
        side.map(&[0]).expect("mapped");
        assert!(CARD_POOL_STATS[4].load(Relaxed) > reused, "the tile given back was given again");
        assert!(CARD_POOL_STATS[3].load(Relaxed) >= cleared + TILE as u64, "the card cleared it");
        // SAFETY: as above.
        rig.run(|list| unsafe { list.CopyBufferRegion(&readback, 0, &second, 0, TILE as u64) });
        // SAFETY: the readback buffer is mapped and read within its size, the copy waited for.
        let zeros = unsafe {
            let mut cpu = std::ptr::null_mut();
            readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: TILE }), Some(&mut cpu)).expect("mapped");
            let zeros = super::all_zero(std::slice::from_raw_parts(cpu.cast::<u8>(), TILE));
            readback.Unmap(0, None);
            zeros
        };
        assert!(zeros, "a tile given again reads zeros ({})", removed(device));
    }

    /// Runs of consecutive tiles for the clear, at most `most` a run.
    #[test]
    fn pick_fresh_takes_never_given_from_the_end() {
        // Heap 0's tile 1 and heap 1's tile 0 were given before.
        let given = |h: u32, t: u32| (h, t) == (0, 1) || (h, t) == (1, 0);
        let mut free = vec![(0, 0), (0, 1), (0, 2), (1, 0), (1, 1)];
        let taken = super::pick_fresh(&mut free, 2, given);
        assert_eq!(taken, [(1, 1), (0, 2)], "from the end, skipping given tiles");
        assert_eq!(free, [(0, 0), (0, 1), (1, 0)], "the rest kept in order");
        let taken = super::pick_fresh(&mut free, 5, given);
        assert_eq!(taken, [(0, 0)], "fewer when there are not as many");
        assert_eq!(free, [(0, 1), (1, 0)]);
        assert!(super::pick_fresh(&mut free, 0, given).is_empty());
    }

    #[test]
    fn scratch_tiles_grow_by_powers_of_two() {
        assert_eq!(super::scratch_tiles_for(0), 256);
        assert_eq!(super::scratch_tiles_for(1), 256);
        assert_eq!(super::scratch_tiles_for(256), 256);
        assert_eq!(super::scratch_tiles_for(257), 512);
        assert_eq!(super::scratch_tiles_for(16_384), 16_384);
        assert_eq!(super::scratch_tiles_for(u32::MAX), u32::MAX, "no overflow");
    }

    #[test]
    fn tile_runs_split() {
        use super::tile_runs;
        assert!(tile_runs(&[], 16).is_empty());
        assert_eq!(tile_runs(&[3], 16), vec![(3, 1)]);
        assert_eq!(tile_runs(&[0, 1, 2, 5, 6, 9], 16), vec![(0, 3), (5, 2), (9, 1)]);
        assert_eq!(tile_runs(&[0, 1, 2, 3, 4], 2), vec![(0, 2), (2, 2), (4, 1)]);
        // Out of order: a new run, nothing lost.
        assert_eq!(tile_runs(&[4, 2, 3], 16), vec![(4, 1), (2, 2)]);
        let many: Vec<u32> = (0..40).collect();
        assert_eq!(tile_runs(&many, 16).iter().map(|r| r.1).sum::<u32>(), 40);
    }

    /// The kinds counted in the card's bytes by their whole size.
    #[test]
    fn counted_whole_kinds() {
        use super::{Kind, counted_whole};
        assert!(counted_whole(Kind::CardAll) && counted_whole(Kind::CardWindow));
        assert!(!counted_whole(Kind::OneSided) && !counted_whole(Kind::Window) && !counted_whole(Kind::WindowOwn));
    }

    /// Whether a reserved buffer can take tiles of a custom write-back heap
    /// in the PC's memory, the GPU reading the CPU's bytes through it and
    /// zeros where it has none, and the CPU seeing the GPU's writes.
    #[test]
    #[ignore = "needs the card; run by hand"]
    fn reserved_buffer_on_write_back_tiles() {
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device");
            return;
        };
        let device = &host.device;
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: a plain query into a structure of the right size.
        unsafe {
            device
                .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
                .expect("options");
        }
        let mut va = D3D12_FEATURE_DATA_GPU_VIRTUAL_ADDRESS_SUPPORT::default();
        // SAFETY: as above.
        let _ = unsafe { device.CheckFeatureSupport(D3D12_FEATURE_GPU_VIRTUAL_ADDRESS_SUPPORT, (&raw mut va).cast(), size_of_val(&va) as u32) };
        eprintln!(
            "TiledResourcesTier {}, ResourceHeapTier {}, GPU VA bits per resource {}, per process {}",
            options.TiledResourcesTier.0, options.ResourceHeapTier.0, va.MaxGPUVirtualAddressBitsPerResource, va.MaxGPUVirtualAddressBitsPerProcess
        );

        const POOL: u64 = 16 << 20;
        const RESERVED: u64 = 256 << 20;
        let start = state();
        let properties = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        unsafe {
            device
                .CreateHeap(&D3D12_HEAP_DESC { SizeInBytes: POOL, Properties: properties, Alignment: 0, Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS }, &mut heap)
                .expect("a write-back heap");
        }
        let heap = heap.expect("a heap");
        let mut alias: Option<ID3D12Resource> = None;
        let mut pool = std::ptr::null_mut();
        // SAFETY: a buffer over the whole heap, mapped.
        unsafe {
            device
                .CreatePlacedResource(
                    &heap,
                    0,
                    &buffer_desc(POOL, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR),
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut alias,
                )
                .expect("a placed buffer");
            alias.as_ref().expect("placed").Map(0, None, Some(&mut pool)).expect("mapped");
        }
        let pool = pool.cast::<u8>();
        let pooled = state();
        say("a write-back heap of 16 MiB, a placed buffer over it, mapped", start, pooled);

        let mut reserved: Option<ID3D12Resource> = None;
        // SAFETY: plain creation.
        let made = unsafe {
            device.CreateReservedResource(
                &buffer_desc(RESERVED, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR),
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut reserved,
            )
        };
        eprintln!("a reserved buffer of 256 MiB: {made:?}; {}", removed(device));
        let reserved = reserved.expect("a reserved buffer");
        let made_reserved = state();
        say("a reserved buffer of 256 MiB made", pooled, made_reserved);
        // SAFETY: a live buffer.
        let gpu_va = unsafe { reserved.GetGPUVirtualAddress() };
        let mut cpu = std::ptr::null_mut();
        // SAFETY: asked of a reserved buffer: expected to fail.
        let mapped = unsafe { reserved.Map(0, None, Some(&mut cpu)) };
        eprintln!("the reserved buffer at GPU {gpu_va:#x}; mapping it for the CPU: {mapped:?}");

        // Tiles 5 and 9 of the buffer: the heap's tiles 0 and 1.
        let map = |queue: &ID3D12CommandQueue, buffer_tile: u32, heap_tile: u32| {
            let at = D3D12_TILED_RESOURCE_COORDINATE { X: buffer_tile, Y: 0, Z: 0, Subresource: 0 };
            let size = D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), ..Default::default() };
            let flags = [D3D12_TILE_RANGE_FLAG_NONE];
            let starts = [heap_tile];
            let counts = [1u32];
            // SAFETY: a live reserved buffer and heap, one tile each, arrays live through the call.
            unsafe {
                queue.UpdateTileMappings(
                    &reserved,
                    1,
                    Some(&raw const at),
                    Some(&raw const size),
                    &heap,
                    1,
                    Some(flags.as_ptr()),
                    Some(starts.as_ptr()),
                    Some(counts.as_ptr()),
                    D3D12_TILE_MAPPING_FLAG_NONE,
                );
            }
        };
        let fill = |tile: usize, seed: u8| {
            // SAFETY: inside the pool's mapping.
            let bytes = unsafe { std::slice::from_raw_parts_mut(pool.add(tile * TILE as usize), TILE as usize) };
            for (i, b) in bytes.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(7) ^ seed;
            }
        };
        fill(0, 0x11);
        fill(1, 0x22);
        crate::host::with_copy_queue_sync(device, |q| {
            map(q, 5, 0);
            map(q, 9, 1);
        })
        .expect("mapped");
        eprintln!("tiles 5 and 9 given the heap's tiles 0 and 1: {}", removed(device));

        let mut rig = Rig::new(device);
        const SEEN: u64 = 16 * TILE;
        let readback = committed(device, D3D12_HEAP_TYPE_READBACK, SEEN, D3D12_RESOURCE_STATE_COPY_DEST);
        let fetch = |rig: &mut Rig| -> Vec<u8> {
            rig.run(|list| unsafe { list.CopyBufferRegion(&readback, 0, &reserved, 0, SEEN) });
            let mut at = std::ptr::null_mut();
            // SAFETY: the readback buffer, read after the copy was waited for.
            unsafe {
                readback.Map(0, None, Some(&mut at)).expect("mapped");
                let got = std::slice::from_raw_parts(at.cast::<u8>(), SEEN as usize).to_vec();
                readback.Unmap(0, None);
                got
            }
        };
        let tile_of = |got: &[u8], t: usize| got[t * TILE as usize..(t + 1) * TILE as usize].to_vec();
        let pool_tile = |t: usize| unsafe { std::slice::from_raw_parts(pool.add(t * TILE as usize), TILE as usize) }.to_vec();
        let got = fetch(&mut rig);
        let zeros_elsewhere = (0..16).filter(|t| *t != 5 && *t != 9).all(|t| tile_of(&got, t).iter().all(|b| *b == 0));
        eprintln!(
            "the GPU reads: tile 5 = the CPU's bytes {}, tile 9 = the CPU's bytes {}, every other tile zeros {zeros_elsewhere}; {}",
            tile_of(&got, 5) == pool_tile(0),
            tile_of(&got, 9) == pool_tile(1),
            removed(device)
        );
        // The CPU writes again with no call in between: the GPU sees it.
        fill(0, 0x33);
        let got = fetch(&mut rig);
        eprintln!("after the CPU wrote tile 5 again with no call: the GPU reads it {}", tile_of(&got, 5) == pool_tile(0));

        // The GPU writes tiles 5 (mapped) and 6 (not): the CPU sees the first, the second is dropped.
        let upload = committed(device, D3D12_HEAP_TYPE_UPLOAD, 2 * TILE, D3D12_RESOURCE_STATE_GENERIC_READ);
        let new: Vec<u8> = (0..2 * TILE as usize).map(|i| (i as u8) ^ 0x5a).collect();
        let mut at = std::ptr::null_mut();
        // SAFETY: the upload buffer's own mapping.
        unsafe {
            upload.Map(0, None, Some(&mut at)).expect("mapped");
            std::ptr::copy_nonoverlapping(new.as_ptr(), at.cast::<u8>(), new.len());
            upload.Unmap(0, None);
        }
        rig.run(|list| unsafe { list.CopyBufferRegion(&reserved, 5 * TILE, &upload, 0, 2 * TILE) });
        let got = fetch(&mut rig);
        eprintln!(
            "the GPU copied into tiles 5 and 6: the CPU sees tile 5 {}, the GPU reads tile 5 {}, tile 6 (no memory) still zeros {}; {}",
            pool_tile(0) == new[..TILE as usize],
            tile_of(&got, 5) == new[..TILE as usize],
            tile_of(&got, 6).iter().all(|b| *b == 0),
            removed(device)
        );

        // A compute shader's unordered-access write lands too (a root UAV).
        // (left to the copy engine's write above; shaders reach the same page tables)

        // What a synchronous mapping of one tile costs.
        let timed = std::time::Instant::now();
        const CALLS: u32 = 200;
        for i in 0..CALLS {
            crate::host::with_copy_queue_sync(device, |q| map(q, 100 + i % 50, 2 + i % 50)).expect("mapped");
        }
        eprintln!(
            "{CALLS} synchronous one-tile mappings (copy queue, signal, wait): {:.1} us a call; {}",
            timed.elapsed().as_secs_f64() * 1e6 / f64::from(CALLS),
            removed(device)
        );
        // Unmapping (NULL ranges) and reading zeros again.
        crate::host::with_copy_queue_sync(device, |q| {
            let at = D3D12_TILED_RESOURCE_COORDINATE { X: 5, Y: 0, Z: 0, Subresource: 0 };
            let size = D3D12_TILE_REGION_SIZE { NumTiles: 1, UseBox: false.into(), ..Default::default() };
            let flags = [D3D12_TILE_RANGE_FLAG_NULL];
            // SAFETY: as above.
            unsafe {
                q.UpdateTileMappings(&reserved, 1, Some(&raw const at), Some(&raw const size), None, 1, Some(flags.as_ptr()), None, None, D3D12_TILE_MAPPING_FLAG_NONE);
            }
        })
        .expect("unmapped");
        let got = fetch(&mut rig);
        eprintln!("tile 5 unmapped: the GPU reads zeros {}; {}", tile_of(&got, 5).iter().all(|b| *b == 0), removed(device));
        drop(rig);
        drop(reserved);
        drop(alias);
        drop(heap);
        say("all let go", made_reserved, state());
    }

    /// The source of copy `c`: 16 MiB, about 70% of its 64 KiB tiles zero,
    /// the rest with 8 KiB of bytes at a place of its own and zeros after.
    fn source(c: usize, len: usize) -> Vec<u8> {
        let mut bytes = vec![0u8; len];
        for t in 0..len / super::TILE {
            let h = (c as u64 * 1_000_003 + t as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 40;
            if h % 10 < 3 {
                let at = t * super::TILE + (t % 8) * 4096;
                for (i, b) in bytes[at..at + 8192].iter_mut().enumerate() {
                    *b = ((i as u8).wrapping_mul(13) ^ (c as u8) ^ (t as u8)) | 1;
                }
            }
        }
        bytes
    }

    /// `N` copies of 16 MiB of mostly zero title bytes, as write-back
    /// buffers of their own (as one-sided copies are made) and as sparse
    /// sides: what each costs the PC's memory, and that the card reads the
    /// title's bytes (zeros and others) from the sparse sides, through a
    /// copy and through a shader, also after the title writes a tile that
    /// was zero, after a declared write and after they are made dense.
    #[test]
    #[ignore = "needs the card; run by hand"]
    fn sparse_sides_cost_and_bytes() {
        use std::sync::atomic::Ordering;
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        use windows::core::s;
        const LEN: usize = 16 << 20;
        const N: usize = 32;
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device");
            return;
        };
        let device = &host.device;
        let sources: Vec<Vec<u8>> = (0..N).map(|c| source(c, LEN)).collect();
        let nonzero_tiles: usize = sources.iter().map(|s| s.chunks(super::TILE).filter(|t| !super::all_zero(t)).count()).sum();
        let nonzero_pages: usize = sources.iter().map(|s| s.chunks(4096).filter(|t| !super::all_zero(t)).count()).sum();
        eprintln!(
            "{N} copies of 16 MiB ({} MiB): {} of {} tiles hold bytes ({:.0}% zero tiles), {} MiB of 4 KiB pages hold bytes",
            N * 16,
            nonzero_tiles,
            N * LEN / super::TILE,
            100.0 * (1.0 - nonzero_tiles as f64 / (N * LEN / super::TILE) as f64),
            (nonzero_pages * 4096) >> 20
        );

        // As today: write-back buffers of their own, the title's bytes written in.
        let start = state();
        let own: Vec<_> = (0..N).map(|_| host.shared_buffer_own(LEN as u64).expect("a write-back buffer")).collect();
        for ((_, data), src) in own.iter().zip(&sources) {
            // SAFETY: inside the buffer's mapping.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), *data, LEN) };
        }
        let owned = state();
        say("as today: write-back buffers of their own, written", start, owned);
        drop(own);
        let before = state();

        // Sparse: the sides, tiles given where the bytes are not zeros, the bytes sent by the card.
        let sides: Vec<_> = (0..N).map(|_| super::make(device, LEN as u64, super::Kind::OneSided).expect("a sparse side")).collect();
        let made = state();
        say("sparse: reserved buffers made", before, made);
        let mut rig = Rig::new(device);
        let upload = committed(device, D3D12_HEAP_TYPE_UPLOAD, LEN as u64, D3D12_RESOURCE_STATE_GENERIC_READ);
        let readback = committed(device, D3D12_HEAP_TYPE_READBACK, LEN as u64, D3D12_RESOURCE_STATE_COPY_DEST);
        let mut up = std::ptr::null_mut();
        // SAFETY: the upload buffer's own mapping, kept.
        unsafe { upload.Map(0, None, Some(&mut up)).expect("mapped") };
        let up = up.cast::<u8>();
        let send = |rig: &mut Rig, resource: &ID3D12Resource, src: &[u8], from: usize, to: usize| {
            // SAFETY: inside the upload buffer; the previous copy was waited for.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().add(from), up.add(from), to - from) };
            rig.run(|list| unsafe { list.CopyBufferRegion(resource, from as u64, &upload, from as u64, (to - from) as u64) });
        };
        let fetch = |rig: &mut Rig, resource: &ID3D12Resource| -> Vec<u8> {
            rig.run(|list| unsafe { list.CopyBufferRegion(&readback, 0, resource, 0, LEN as u64) });
            let mut at = std::ptr::null_mut();
            // SAFETY: read after the copy was waited for.
            unsafe {
                readback.Map(0, None, Some(&mut at)).expect("mapped");
                let got = std::slice::from_raw_parts(at.cast::<u8>(), LEN).to_vec();
                readback.Unmap(0, None);
                got
            }
        };
        let began = std::time::Instant::now();
        for ((resource, side), src) in sides.iter().zip(&sources) {
            side.map_nonzero(&[(0, LEN)], |at, to| to.copy_from_slice(&src[at..at + to.len()])).expect("mapped");
            send(&mut rig, resource, src, 0, LEN);
        }
        let took = began.elapsed();
        let sent = state();
        let given: u32 = sides.iter().map(|(_, s)| s.mapped_tiles()).sum();
        say(&format!("sparse: tiles given where the bytes are not zeros ({given} tiles, {} MiB), the bytes sent", (given as usize * super::TILE) >> 20), made, sent);
        say("sparse in all (from before the reserved buffers)", before, sent);
        eprintln!("(looking, mapping and sending the {N} copies took {:.1} ms)", took.as_secs_f64() * 1000.0);
        let all_same = sides.iter().zip(&sources).all(|((r, _), src)| fetch(&mut rig, r) == *src);
        eprintln!("the card reads every copy's bytes, zeros and others, by a copy: {all_same}; {}", removed(device));
        assert!(all_same);

        // A shader reads them too (a root view; one word of each tile, at its bytes' place).
        const SOURCE: &str = "#define RS \"SRV(t0), UAV(u0)\"\nByteAddressBuffer s : register(t0);\nRWByteAddressBuffer o : register(u0);\n\
            [RootSignature(RS)]\n[numthreads(64, 1, 1)]\nvoid main(uint3 i : SV_DispatchThreadID) { o.Store(i.x * 4, s.Load(i.x * 65536 + (i.x % 8) * 4096)); }\n";
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; then the blob's bytes.
        let (root, pso): (ID3D12RootSignature, ID3D12PipelineState) = unsafe {
            D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("sparse"), None, None, s!("main"), s!("cs_5_1"), 0, 0, &mut code, None).expect("compiled");
            let code = code.expect("code");
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).expect("a root signature");
            let pso = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                    ..Default::default()
                })
                .expect("a pipeline");
            (root, pso)
        };
        let words = LEN / super::TILE;
        let out = {
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &buffer_desc((words * 4) as u64, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR),
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        None,
                        &mut made,
                    )
                    .expect("a buffer");
            }
            made.expect("a buffer")
        };
        let barrier = |before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer, not released by the barrier.
                    pResource: unsafe { std::mem::transmute_copy(&out) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
            ..Default::default()
        };
        let shade = |rig: &mut Rig, resource: &ID3D12Resource| -> Vec<u32> {
            rig.run(|list| unsafe {
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                list.SetComputeRootShaderResourceView(0, resource.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
                list.Dispatch((words / 64) as u32, 1, 1);
                list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&readback, 0, &out, 0, (words * 4) as u64);
                list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
            });
            let mut at = std::ptr::null_mut();
            // SAFETY: read after the run was waited for.
            unsafe {
                readback.Map(0, None, Some(&mut at)).expect("mapped");
                let got = std::slice::from_raw_parts(at.cast::<u32>(), words).to_vec();
                readback.Unmap(0, None);
                got
            }
        };
        let expect = |src: &[u8]| -> Vec<u32> {
            (0..words)
                .map(|t| {
                    let at = t * super::TILE + (t % 8) * 4096;
                    u32::from_le_bytes([src[at], src[at + 1], src[at + 2], src[at + 3]])
                })
                .collect()
        };
        let shaded = sides.iter().zip(&sources).take(4).all(|((r, _), src)| shade(&mut rig, r) == expect(src));
        let zeros_read = expect(&sources[0]).iter().filter(|w| **w == 0).count();
        eprintln!(
            "a shader reads the bytes through a root view (4 copies, {words} words each, {zeros_read} of copy 0's from tiles without memory): {shaded}; {}",
            removed(device)
        );
        assert!(shaded);

        // The title writes bytes into a tile that was zeros: given memory at the send, then read.
        let (resource, side) = &sides[1];
        let mut src = sources[1].clone();
        let zero_tile = (0..words).find(|&t| super::all_zero(&src[t * super::TILE..(t + 1) * super::TILE])).expect("a zero tile");
        assert!(!side.is_mapped(zero_tile as u32));
        let (a, b) = (zero_tile * super::TILE + 100, zero_tile * super::TILE + 300);
        src[a..b].fill(0x77);
        side.map_nonzero(&[(a, b)], |at, to| to.copy_from_slice(&src[at..at + to.len()])).expect("mapped");
        send(&mut rig, resource, &src, a, b);
        let written = fetch(&mut rig, resource) == src;
        eprintln!("the title wrote a tile that was zeros: given memory {}, the card reads it all {written}", side.is_mapped(zero_tile as u32));
        assert!(written);
        // Zeros sent into a tile without memory: nothing given, still zeros.
        let other = (0..words).find(|&t| !side.is_mapped(t as u32)).expect("another zero tile");
        let tiles_before = side.mapped_tiles();
        side.map_nonzero(&[(other * super::TILE, (other + 1) * super::TILE)], |at, to| to.copy_from_slice(&src[at..at + to.len()])).expect("mapped");
        send(&mut rig, resource, &src, other * super::TILE, (other + 1) * super::TILE);
        assert_eq!(side.mapped_tiles(), tiles_before);
        assert!(fetch(&mut rig, resource) == src);
        // A declared write by the card: its range given memory first.
        let (resource2, side2) = &sides[2];
        let mut src2 = sources[2].clone();
        let zero2 = (0..words - 4).find(|&t| !side2.is_mapped(t as u32)).expect("a zero tile");
        let (a2, b2) = (zero2 * super::TILE + 4000, zero2 * super::TILE + 4000 + 3 * super::TILE);
        side2.map_range(a2, b2).expect("mapped");
        src2[a2..b2].iter_mut().enumerate().for_each(|(i, v)| *v = i as u8 | 0x80);
        send(&mut rig, resource2, &src2, a2, b2);
        let declared = fetch(&mut rig, resource2) == src2;
        // Made dense: every tile has memory, the bytes are what they were.
        side2.make_dense().expect("dense");
        let dense_same = side2.is_dense() && fetch(&mut rig, resource2) == src2;
        eprintln!(
            "a declared write landed {declared}; made dense, all {} tiles given and the bytes unchanged {dense_same}; {}",
            side2.tiles(),
            removed(device)
        );
        assert!(declared && dense_same);

        let s = |i: usize| super::STATS[i].load(Ordering::Relaxed);
        eprintln!(
            "mapping calls {} in {} us ({:.0} us a call), tiles given {}, the pool's heaps {} MiB",
            s(4),
            s(5),
            s(5) as f64 / s(4).max(1) as f64,
            s(2),
            s(3) >> 20
        );
        let held = state();
        drop(sides);
        let gone = state();
        say("the sparse sides let go", held, gone);
        // (What the driver frees after a heap goes may come later: looked at again.)
        rig.wait();
        crate::host::with_copy_queue_sync(device, |_| {}).expect("the copy queue");
        std::thread::sleep(std::time::Duration::from_millis(500));
        say("the sparse sides let go, half a second later", held, state());
        eprintln!("after: tiles given {}, sides alive {}, the pool's heaps {} MiB (one kept)", s(2), s(0), s(3) >> 20);
        assert_eq!(s(2), 0);
        assert_eq!(s(0), 0);
    }

    /// `VICTORY_SPARSE_LEAST_KB` and the size rule.
    #[test]
    fn least_and_wanted() {
        assert_eq!(super::least_of(None), super::LEAST);
        assert_eq!(super::least_of(Some(1024)), 1 << 20);
        assert_eq!(super::least_of(Some(64)), 64 << 10);
        assert_eq!(super::least_of(Some(100)), super::LEAST, "not a multiple of 64");
        assert_eq!(super::least_of(Some(0)), super::LEAST);
        let least = super::LEAST;
        assert!(!super::wanted(false, 8 << 20, least), "switch off");
        assert!(!super::wanted(true, least - 1, least));
        assert!(super::wanted(true, least, least), "a 4 MiB window (a pool piece today) is taken");
        assert!(super::wanted(true, 6 << 20, least), "a 6 MiB window (unsized ask: 4 MiB cell and 2 MiB reach)");
        assert!(!super::wanted(true, 1 << 30, least), "the compare counts in 32 bits");
    }

    /// Vertex and index fetch (the input assembler) from a sparse side whose
    /// tiles have memory in places: what lies in tiles without memory is read
    /// as zeros, and the draw runs. Tier 4 says so; this card shows it.
    ///
    /// A point list of 64 points, all on the one pixel, each point's pixel
    /// shader writing what its vertex brought (a word of the vertex buffer and
    /// `SV_VertexID`) to a buffer at `SV_PrimitiveID`. The side has 4 tiles:
    /// 0 and 2 with memory (bytes), 1 and 3 without.
    /// - Not indexed, the vertex buffer's view begins 32 vertices before tile
    ///   1: points 0-31 read tile 0, 32-63 tile 1 (no memory: zeros).
    /// - Indexed (32-bit), the index buffer's view begins 32 indices before
    ///   tile 3: indices 0-31 from tile 2 (31 down to 0), 32-63 from tile 3
    ///   (no memory: index 0, vertex 0).
    #[test]
    #[ignore = "needs the card; run by hand"]
    fn input_assembler_reads_tiles_without_memory_as_zeros() {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::{D3D_PRIMITIVE_TOPOLOGY_POINTLIST, ID3DBlob};
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32B32A32_UINT};
        use windows::core::s;
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device");
            return;
        };
        let device = &host.device;
        const LEN: usize = 4 * super::TILE;
        const STRIDE: usize = 16;
        const POINTS: usize = 64;
        let vb_at = super::TILE - 32 * STRIDE;
        let ib_at = 3 * super::TILE - 32 * 4;
        // The copy's bytes: vertices 0-31 (in tile 0) hold 0x1000 + i, then 0xa, 0xb, 0xc;
        // indices 0-31 (in tile 2) are 31 - j; tiles 1 and 3 all zeros.
        let mut bytes = vec![0u8; LEN];
        for i in 0..32 {
            for (k, w) in [0x1000 + i as u32, 0xa, 0xb, 0xc].into_iter().enumerate() {
                let at = vb_at + i * STRIDE + 4 * k;
                bytes[at..at + 4].copy_from_slice(&w.to_le_bytes());
            }
            let at = ib_at + 4 * i;
            bytes[at..at + 4].copy_from_slice(&(31 - i as u32).to_le_bytes());
        }
        let (resource, side) = super::make(device, LEN as u64, super::Kind::OneSided).expect("a sparse side");
        side.map_nonzero(&[(0, LEN)], |at, to| to.copy_from_slice(&bytes[at..at + to.len()])).expect("mapped");
        assert!(side.is_mapped(0) && !side.is_mapped(1) && side.is_mapped(2) && !side.is_mapped(3));
        let mut rig = Rig::new(device);
        let upload = committed(device, D3D12_HEAP_TYPE_UPLOAD, LEN as u64, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut up = std::ptr::null_mut();
        // SAFETY: the upload buffer's own mapping.
        unsafe {
            upload.Map(0, None, Some(&mut up)).expect("mapped");
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), up.cast::<u8>(), LEN);
            upload.Unmap(0, None);
        }
        // The send, as the host does it: the whole copy (zeros into tiles 1 and 3 are dropped).
        rig.run(|list| unsafe { list.CopyBufferRegion(&resource, 0, &upload, 0, LEN as u64) });

        const SOURCE: &str = "#define RS \"RootFlags(ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT), UAV(u0)\"\n\
            struct VI { uint4 v : V; uint id : SV_VertexID; };\n\
            struct VO { float4 p : SV_Position; nointerpolation uint2 d : D; };\n\
            [RootSignature(RS)] VO vs(VI i) { VO o; o.p = float4(0, 0, 0.5, 1); o.d = uint2(i.v.x, i.id); return o; }\n\
            RWByteAddressBuffer o : register(u0);\n\
            [RootSignature(RS)] void ps(VO i, uint prim : SV_PrimitiveID) { o.Store2(prim * 8, i.d); }\n";
        let compile = |entry: windows::core::PCSTR, target: windows::core::PCSTR| -> Vec<u8> {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            // SAFETY: the source and names live through the call; then the blobs' bytes.
            unsafe {
                let made = D3DCompile(SOURCE.as_ptr().cast(), SOURCE.len(), s!("ia"), None, None, entry, target, 0, 0, &mut code, Some(&mut errors));
                if made.is_err() {
                    let e = errors.expect("errors");
                    panic!("{}", String::from_utf8_lossy(std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize())));
                }
                let code = code.expect("code");
                std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()).to_vec()
            }
        };
        let (vs, ps) = (compile(s!("vs"), s!("vs_5_1")), compile(s!("ps"), s!("ps_5_1")));
        // SAFETY: plain creation from the compiled bytes.
        let root: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, &vs) }.expect("a root signature");
        let elements = [D3D12_INPUT_ELEMENT_DESC {
            SemanticName: s!("V"),
            SemanticIndex: 0,
            Format: DXGI_FORMAT_R32G32B32A32_UINT,
            InputSlot: 0,
            AlignedByteOffset: 0,
            InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA,
            InstanceDataStepRate: 0,
        }];
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer, not released by the description.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
            SampleMask: u32::MAX,
            RasterizerState: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_NONE,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            InputLayout: D3D12_INPUT_LAYOUT_DESC { pInputElementDescs: elements.as_ptr(), NumElements: elements.len() as u32 },
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT,
            NumRenderTargets: 0,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask = 0;
        // SAFETY: a description whose arrays live through the call.
        let pso: ID3D12PipelineState = unsafe { device.CreateGraphicsPipelineState(&desc) }.expect("a pipeline");

        let out_bytes = (POINTS * 8) as u64;
        let out = {
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                        D3D12_HEAP_FLAG_NONE,
                        &buffer_desc(out_bytes, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR),
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut made,
                    )
                    .expect("a buffer");
            }
            made.expect("a buffer")
        };
        let marks = committed(device, D3D12_HEAP_TYPE_UPLOAD, out_bytes, D3D12_RESOURCE_STATE_GENERIC_READ);
        let readback = committed(device, D3D12_HEAP_TYPE_READBACK, out_bytes, D3D12_RESOURCE_STATE_COPY_DEST);
        // SAFETY: the upload buffer's own mapping: 0xffffffff where no point wrote.
        unsafe {
            let mut at = std::ptr::null_mut();
            marks.Map(0, None, Some(&mut at)).expect("mapped");
            std::ptr::write_bytes(at.cast::<u8>(), 0xff, out_bytes as usize);
            marks.Unmap(0, None);
        }
        let barrier = |before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES| D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                    // SAFETY: a borrowed pointer, not released by the barrier.
                    pResource: unsafe { std::mem::transmute_copy(&out) },
                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                    StateBefore: before,
                    StateAfter: after,
                }),
            },
            ..Default::default()
        };
        // SAFETY: a live buffer.
        let base = unsafe { resource.GetGPUVirtualAddress() };
        let draw = |rig: &mut Rig, indexed: bool| -> Vec<[u32; 2]> {
            rig.run(|list| unsafe {
                list.CopyBufferRegion(&out, 0, &marks, 0, out_bytes);
                list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pso);
                list.SetGraphicsRootUnorderedAccessView(0, out.GetGPUVirtualAddress());
                list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_POINTLIST);
                list.RSSetViewports(&[D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 1.0, Height: 1.0, MinDepth: 0.0, MaxDepth: 1.0 }]);
                list.RSSetScissorRects(&[windows::Win32::Foundation::RECT { left: 0, top: 0, right: 1, bottom: 1 }]);
                if indexed {
                    // The vertex buffer over tile 0's vertices only (0-31 begin at `vb_at`).
                    list.IASetVertexBuffers(
                        0,
                        Some(&[D3D12_VERTEX_BUFFER_VIEW { BufferLocation: base + vb_at as u64, SizeInBytes: (32 * STRIDE) as u32, StrideInBytes: STRIDE as u32 }]),
                    );
                    list.IASetIndexBuffer(Some(&D3D12_INDEX_BUFFER_VIEW { BufferLocation: base + ib_at as u64, SizeInBytes: (POINTS * 4) as u32, Format: DXGI_FORMAT_R32_UINT }));
                    list.DrawIndexedInstanced(POINTS as u32, 1, 0, 0, 0);
                } else {
                    list.IASetVertexBuffers(
                        0,
                        Some(&[D3D12_VERTEX_BUFFER_VIEW { BufferLocation: base + vb_at as u64, SizeInBytes: (POINTS * STRIDE) as u32, StrideInBytes: STRIDE as u32 }]),
                    );
                    list.DrawInstanced(POINTS as u32, 1, 0, 0);
                }
                list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&readback, 0, &out, 0, out_bytes);
                list.ResourceBarrier(&[barrier(D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
            });
            let mut at = std::ptr::null_mut();
            // SAFETY: read after the run was waited for.
            unsafe {
                readback.Map(0, None, Some(&mut at)).expect("mapped");
                let got = std::slice::from_raw_parts(at.cast::<[u32; 2]>(), POINTS).to_vec();
                readback.Unmap(0, None);
                got
            }
        };
        let vertices = draw(&mut rig, false);
        let want_vertices: Vec<[u32; 2]> = (0..POINTS as u32).map(|i| [if i < 32 { 0x1000 + i } else { 0 }, i]).collect();
        eprintln!(
            "not indexed: points 0-31 (tile 0, memory) read {:x?}..; points 32-63 (tile 1, no memory) read {:x?}..; as expected {}; {}",
            &vertices[..2],
            &vertices[32..34],
            vertices == want_vertices,
            removed(device)
        );
        assert_eq!(vertices, want_vertices, "vertex fetch: tiles with memory read their bytes, tiles without read zeros");
        let indexed = draw(&mut rig, true);
        let want_indexed: Vec<[u32; 2]> = (0..POINTS as u32)
            .map(|j| {
                let v = if j < 32 { 31 - j } else { 0 };
                [0x1000 + v, v]
            })
            .collect();
        eprintln!(
            "indexed: indices 0-31 (tile 2, memory) gave {:x?}..; indices 32-63 (tile 3, no memory) gave {:x?}..; as expected {}; {}",
            &indexed[..2],
            &indexed[32..34],
            indexed == want_indexed,
            removed(device)
        );
        assert_eq!(indexed, want_indexed, "index fetch: tiles without memory read as index 0");
        // SAFETY: a plain query.
        assert!(unsafe { device.GetDeviceRemovedReason() }.is_ok());
    }
}
