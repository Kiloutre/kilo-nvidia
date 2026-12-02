//! The card's memory by owner, from the layer's own records (`VICTORY_VRAM_CENSUS=1`, read once at
//! launch; off by default).
//!
//! Nobody had put the card's memory in one place: the texture queue's room line says what the
//! queue weighs, the sides line what the copies of title memory hold, the hardware ray-tracing
//! lines what their structures hold, and DXGI how much the process uses. In the S14 landing smoke
//! run (2026-12-02 05:55) the card stood at 12,855 of 14,419 MB; 3,741 MB were texture copies and
//! 5,232 MB copies of title buffers and windows, and some 3.4 GB were not named by any line.
//!
//! With the switch, every ten seconds one line under its own target (`victory_gpu::vramcensus`,
//! so `VICTORY_LOG` needs `,victory_gpu::vramcensus=info`) gives, in MB:
//! - each owner ([`Owner`]), from the counters the layer keeps for its own lines (no new walk of
//!   the card), and two it did not count before: the swap chain and the shader-visible view heaps;
//! - their sum against DXGI's local `CurrentUsage` and `Budget`, and what is left unnamed (the
//!   driver's own, DLSS and frame generation, which allocate through Streamline with no callback of
//!   ours, pipelines, query heaps, the shared-zero buffers, and everything below one MB);
//! - the 20 largest single allocations it knows: host textures of 2 MiB and more (noted as they
//!   are made and let go, only with the switch), and the card sides of copies of title buffers,
//!   windows and ray-tracing arenas (a walk over the copies in the card's memory, as
//!   `shadow::carded_copies`, every ten seconds).
//!
//! A second line under the same target measures waste: what windows' card sides hold that nothing
//! reads (never copied from title memory, below the lowest ask, past 1 MiB above the highest:
//! what `VICTORY_WINDOW_TAILS=1` and `VICTORY_WINDOW_KB=1024` would not make), from the same walk;
//! and once a minute, the host copies of title textures whose title memory another copy's
//! overlaps (aliased targets, views of one memory with another description), from a walk of the
//! texture table on a thread of its own (`resource::census_copies`: about a millisecond per 20,000
//! textures under the table's lock), a third line. A fourth, every ten seconds from the same walk
//! as the second, puts the title buffers' card sides against the title bytes they hold: each is
//! rounded up to 64 KiB, so thousands of buffers of a few KiB take 64 KiB of the card each. A
//! fifth, every ten seconds, gives what slot eviction's last look found of textures bindless slots
//! keep on the card, and the bytes of those no shader sampled (`Bindless`), with or without
//! `victory_gpu::sampled` in the log's targets.
//!
//! Off, it costs one load of a `OnceLock` where a host texture is made or let go.
#![cfg_attr(not(windows), allow(dead_code))]

/// One MiB.
pub(crate) const MIB: u64 = 1 << 20;

/// Who holds the card's memory, as the layer counts it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Owner {
    /// Host copies of textures the title fills (`resource::KINDS[1]`), whole or in texture blocks.
    TexturesFilled,
    /// Tiles given to textures made level by level (`tiles::given_total`).
    TextureTiles,
    /// Host textures the host writes: render targets, depth, unordered access, and the colour
    /// twins of depth (`resource::HOST_TEXTURES[1]` less the above).
    TexturesWritten,
    /// Physical chunks of aliased transient targets (`alias_rt::allocated_bytes`).
    AliasedTargets,
    /// Free bytes in texture blocks, spare empty blocks included (`pool::texture_room`).
    TextureBlocksFree,
    /// Tile heaps' bytes not given to a texture (`tiles::STATS[3]` less the given ones).
    TileHeapsFree,
    /// Device-local card sides of title buffers' copies (`shadow::CARD_VRAM_BYTES`).
    Buffers,
    /// Device-local card sides of windows of title memory (`shadow::WINDOW_CARD_BYTES`).
    Windows,
    /// Windows in card memory the CPU maps (`shadow::WINDOW_MAPPED_BYTES`).
    WindowsMapped,
    /// Ray-tracing arenas on the card (`shadow::ARENA_CARD_BYTES`).
    Arenas,
    /// The hashes of copies whose shaders write them (`shadow::CARD_BYTES[1]`: bytes asked, each
    /// buffer at least 64 KiB on the card).
    HashTwins,
    /// Hardware ray tracing: acceleration structures alive (`hwrt` `STATS[14]`).
    RayStructures,
    /// Hardware ray tracing: spare build scratch and input pieces kept (`hwrt` lease pool).
    RaySpare,
    /// Buffers of 64 KiB made ahead for card copies (`ahead`).
    Ahead,
    /// The swap chain's buffers (counted here when it is made or resized).
    SwapChain,
    /// Shader-visible view and sampler heaps (counted here as they are made; never let go).
    ViewHeaps,
    /// The shared buffer of zeros textures are cleared from, with those it outgrew while they are
    /// kept (`texture::shared_zeros_bytes`, `VICTORY_SHARED_ZEROS_LET_GO`).
    SharedZeros,
    /// DLSS's own resources, measured: the growth of the card's use (DXGI local) across the
    /// evaluate that made them after the last change of mode, size or network
    /// ([`dlss_made`]; 0 after the title's upscaler is destroyed). Allocations other threads made
    /// during that call land in it too.
    DlssMeasured,
}

impl Owner {
    pub(crate) const ALL: [Owner; 18] = [
        Owner::TexturesFilled,
        Owner::TextureTiles,
        Owner::TexturesWritten,
        Owner::AliasedTargets,
        Owner::TextureBlocksFree,
        Owner::TileHeapsFree,
        Owner::Buffers,
        Owner::Windows,
        Owner::WindowsMapped,
        Owner::Arenas,
        Owner::HashTwins,
        Owner::RayStructures,
        Owner::RaySpare,
        Owner::Ahead,
        Owner::SwapChain,
        Owner::ViewHeaps,
        Owner::SharedZeros,
        Owner::DlssMeasured,
    ];

    /// The key the line gives it.
    pub(crate) fn key(self) -> &'static str {
        match self {
            Owner::TexturesFilled => "textures_filled",
            Owner::TextureTiles => "texture_tiles",
            Owner::TexturesWritten => "textures_written",
            Owner::AliasedTargets => "aliased_targets",
            Owner::TextureBlocksFree => "texture_blocks_free",
            Owner::TileHeapsFree => "tile_heaps_free",
            Owner::Buffers => "buffers",
            Owner::Windows => "windows",
            Owner::WindowsMapped => "windows_mapped",
            Owner::Arenas => "rt_arenas",
            Owner::HashTwins => "hash_twins",
            Owner::RayStructures => "rt_structures",
            Owner::RaySpare => "rt_spare",
            Owner::Ahead => "ahead_64k",
            Owner::SwapChain => "swap_chain",
            Owner::ViewHeaps => "view_heaps",
            Owner::SharedZeros => "shared_zeros",
            Owner::DlssMeasured => "dlss_measured",
        }
    }
}

/// One allocation for the largest list: what it is, and its bytes on the card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Big {
    pub bytes: u64,
    pub what: String,
}

/// The `n` largest of `all`, the largest first (ties: by `what`, so the line is stable).
pub(crate) fn largest(mut all: Vec<Big>, n: usize) -> Vec<Big> {
    all.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.what.cmp(&b.what)));
    all.truncate(n);
    all
}

/// What the owners add up to against the card's use: the sum, and the use less it (negative when
/// the owners count more than DXGI says is in use, e.g. memory the system has not made resident).
pub(crate) fn tally(parts: &[(Owner, u64)], used: u64) -> (u64, i64) {
    let counted = parts.iter().map(|&(_, b)| b).fold(0u64, u64::saturating_add);
    let rest = i128::from(used) - i128::from(counted);
    (counted, rest.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64)
}

/// Bytes a texel of the DXGI formats a swap chain takes, in sixteenths of a byte: 8 bytes for
/// R16G16B16A16 (9 to 14), 4 for any other (R8G8B8A8, B8G8R8A8, R10G10B10A2).
fn swap_texel_sixteenths(format: u32) -> u64 {
    if (9..=14).contains(&format) { 128 } else { 64 }
}

/// The swap chain's bytes: `buffers` buffers of `width` x `height` texels of `format`, each
/// rounded up to 64 KiB as a committed texture is.
pub(crate) fn swap_chain_bytes(width: u32, height: u32, format: u32, buffers: u32) -> u64 {
    const PLACE: u64 = 64 << 10;
    let one = (u64::from(width) * u64::from(height) * swap_texel_sixteenths(format)).div_ceil(16);
    one.div_ceil(PLACE) * PLACE * u64::from(buffers)
}

/// MB, rounded to the nearest.
fn mb(bytes: u64) -> u64 {
    (bytes + MIB / 2) / MIB
}

/// The census line: `parts` by owner, against DXGI's local `budget` and `used` and the shared
/// (non-local) use, and the largest allocations `top`.
pub(crate) fn line(parts: &[(Owner, u64)], budget: u64, used: u64, shared_used: u64, top: &[Big]) -> String {
    use std::fmt::Write;
    let (counted, rest) = tally(parts, used);
    let mut s = String::new();
    let _ = write!(
        s,
        "VRAM census (MB): the card's own {} in use of a budget of {} (DXGI local, {:.1} %); counted by owner {}, not counted {}{} ({:.1} % of the use);",
        mb(used),
        mb(budget),
        used as f64 * 100.0 / budget.max(1) as f64,
        mb(counted),
        if rest < 0 { "-" } else { "" },
        mb(rest.unsigned_abs()),
        rest as f64 * 100.0 / used.max(1) as f64,
    );
    for &(owner, bytes) in parts {
        let _ = write!(s, " {}={}", owner.key(), mb(bytes));
    }
    let _ = write!(s, "; the PC's shared with the card {} in use; largest {}:", mb(shared_used), top.len());
    for (i, big) in top.iter().enumerate() {
        let _ = write!(s, "{} {:.1} {}", if i == 0 { "" } else { "," }, big.bytes as f64 / MIB as f64, big.what);
    }
    s
}

/// What a host texture is, for the largest list: its kind by the flags it was made with
/// (`flags`: D3D12 resource flags), dimensions, levels and format.
pub(crate) fn texture_what(flags: u32, width: u64, height: u32, depth: u16, levels: u16, format: u32) -> String {
    // D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, _DEPTH_STENCIL, _UNORDERED_ACCESS.
    let kind = if flags & 0x2 != 0 {
        "depth texture"
    } else if flags & 0x1 != 0 {
        "target texture"
    } else if flags & 0x4 != 0 {
        "UAV texture"
    } else {
        "texture"
    };
    format!("{kind} {width}x{height}x{depth} {levels} levels format {format}")
}

/// What windows' card sides hold that nothing reads, from the same walk as the largest list
/// (`shadow::census_sides`): the measure of the window grid's waste (results of job `vramcensus`
/// §3 #1, estimated before from runs 60 and 65 only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WindowWaste {
    /// Windows with a card side in the card's memory, and those sides' bytes.
    pub windows: u64,
    pub bytes: u64,
    /// Of windows shaders were never declared to write: bytes of their 64 KiB pages never copied
    /// from title memory (zeros the host made, read by nothing).
    pub never_copied: u64,
    /// Bytes below the 256 KiB step of the lowest address asked for (`shadow::trim`), and of
    /// those, the bytes in windows asked for without a length: what `VICTORY_WINDOW_TAILS=1` would
    /// not make.
    pub below_ask: u64,
    pub below_unsized: u64,
    /// Bytes past the 1 MiB line above the highest address asked for, in windows only asked for
    /// with a length: what `VICTORY_WINDOW_KB=1024` would not make.
    pub above_ask: u64,
}

/// Title buffers' card sides against the title bytes they hold, from the same walk as the largest
/// list (`shadow::census_sides`). A card side is the title buffer rounded up to 64 KiB, the least a
/// D3D12 buffer of its own takes: in the S14 smoke run 3,234 buffers under 64 KiB (1,415 of
/// 4 KiB, 1,400 of 1,040 bytes) held 10.2 MiB of title memory in 202 MiB of card sides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct BufferSlack {
    /// Title buffers with a card side in the card's own memory, those sides' bytes, and the title
    /// bytes they hold.
    pub buffers: u64,
    pub bytes: u64,
    pub data: u64,
    /// Of them, those under 64 KiB of title memory, the same three.
    pub small: u64,
    pub small_bytes: u64,
    pub small_data: u64,
}

impl BufferSlack {
    /// One title buffer of `len` title bytes whose card side is `side` bytes.
    pub(crate) fn add(&mut self, side: u64, len: u64) {
        let data = len.min(side);
        self.buffers += 1;
        self.bytes += side;
        self.data += data;
        if len < 64 << 10 {
            self.small += 1;
            self.small_bytes += side;
            self.small_data += data;
        }
    }
}

/// The title buffers' line: their card sides, what those hold, and the rounding to 64 KiB.
pub(crate) fn buffer_line(b: &BufferSlack) -> String {
    format!(
        "VRAM census, title buffers (MB): {} on the card in {} MB holding {} MB of title memory ({} MB of rounding to 64 KiB); \
         of them {} under 64 KiB in {} MB holding {} MB",
        b.buffers,
        mb(b.bytes),
        mb(b.data),
        mb(b.bytes - b.data),
        b.small,
        mb(b.small_bytes),
        mb(b.small_data),
    )
}

/// What slot eviction's last look found of textures that bindless slots keep on the card (results
/// of job `vramcensus` §3 #12), and what `VICTORY_SAMPLED_SHRINK=1` did with them. The same numbers
/// as `victory_gpu::sampled`'s line, which the S14 smoke run's `VICTORY_LOG` left out: here they
/// come with the census whatever the log's targets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Bindless {
    /// How long ago the last look was (ms; `None`: none yet: slot eviction looks only while the
    /// card is over its line), and whether eviction is evicting now (it was at the look).
    pub age_ms: Option<u64>,
    pub evicting: bool,
    /// Idle-looking texture copies it looked at; kept as a draw's table showed one of their slots;
    /// shown by a slot it may not take (picked by index, dynamic, or never shown by a table).
    pub idle: u64,
    pub drawn: u64,
    pub pinned: u64,
    /// Of the pinned: those no shader marked within the idle time (with `VICTORY_SAMPLED_MARKS=1`;
    /// else 0), and their copies' bytes.
    pub cold: u64,
    pub cold_bytes: u64,
    /// `VICTORY_SAMPLED_SHRINK=1`: whether it is on; textures small now; since the start, made
    /// small and the bytes of the copies they had (not the bytes saved: less the small copies);
    /// grown again on a shader's mark, on a later look or view of them, with the switch turned off.
    pub shrink_on: bool,
    pub small_now: u64,
    pub shrunk: u64,
    pub shrunk_bytes: u64,
    pub grown: [u64; 3],
}

/// The bindless line: [`Bindless`].
pub(crate) fn bindless_line(b: &Bindless) -> String {
    let look = match b.age_ms {
        None => "slot eviction has not looked yet (it looks only while the card is over its line)".to_string(),
        Some(ms) => format!(
            "slot eviction's last look {} s ago (now {}): {} idle-looking texture copies, {} kept as a table showed them, \
             {} shown by a slot it may not take; of those, {} marked by no shader within the idle time: {} MB",
            ms / 1000,
            if b.evicting { "evicting" } else { "not evicting" },
            b.idle,
            b.drawn,
            b.pinned,
            b.cold,
            mb(b.cold_bytes),
        ),
    };
    let shrink = if b.shrink_on || b.shrunk > 0 {
        format!(
            "; made small for that (VICTORY_SAMPLED_SHRINK={}): {} now; since the start {} from {} MB of copies, grown again {} on a shader's mark, {} on a look or a later view, {} with the switch off",
            u8::from(b.shrink_on),
            b.small_now,
            b.shrunk,
            mb(b.shrunk_bytes),
            b.grown[0],
            b.grown[1],
            b.grown[2],
        )
    } else {
        String::new()
    };
    format!("VRAM census, bindless textures (MB): {look}{shrink}")
}

/// Host copies of title textures whose title memory another copy's overlaps: for each run of
/// overlapping title ranges, every copy but the largest (aliased targets the console reuses, and
/// views of one texture's memory with another description).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct SharedMemory {
    /// Copies counted (all of each run but its largest) and their bytes: of textures the title
    /// fills, and of textures the host writes (targets, depth, UAV).
    pub copies: u64,
    pub filled: u64,
    pub written: u64,
    /// Runs of overlapping title ranges with two copies or more.
    pub runs: u64,
}

/// [`SharedMemory`] of `copies`: (title address, title bytes, host copy bytes, whether the host
/// writes it). Copies of no title bytes or no host bytes are left out.
pub(crate) fn shared_memory(mut copies: Vec<(u64, u64, u64, bool)>) -> SharedMemory {
    copies.retain(|&(_, len, bytes, _)| len > 0 && bytes > 0);
    copies.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    let mut out = SharedMemory::default();
    let mut i = 0;
    while i < copies.len() {
        // One run: copies whose title range begins before the run's end so far.
        let mut end = copies[i].0.saturating_add(copies[i].1);
        let mut j = i + 1;
        while j < copies.len() && copies[j].0 < end {
            end = end.max(copies[j].0.saturating_add(copies[j].1));
            j += 1;
        }
        if j - i > 1 {
            let run = &copies[i..j];
            // The largest stays (the first of equals, so the count is stable).
            let keep = run.iter().enumerate().max_by(|a, b| a.1.2.cmp(&b.1.2).then(b.0.cmp(&a.0))).map_or(0, |(k, _)| k);
            out.runs += 1;
            for (k, &(_, _, bytes, written)) in run.iter().enumerate() {
                if k == keep {
                    continue;
                }
                out.copies += 1;
                if written {
                    out.written += bytes;
                } else {
                    out.filled += bytes;
                }
            }
        }
        i = j;
    }
    out
}

/// The window waste line: what windows' card sides hold that nothing reads.
pub(crate) fn waste_line(w: &WindowWaste) -> String {
    format!(
        "VRAM census, waste (MB): windows on the card {} ({} MB): never copied from title memory {}, below the lowest ask {} \
         (of which asked without a length {}: VICTORY_WINDOW_TAILS=1), past the 1 MiB line above the highest ask {} (VICTORY_WINDOW_KB=1024)",
        w.windows,
        mb(w.bytes),
        mb(w.never_copied),
        mb(w.below_ask),
        mb(w.below_unsized),
        mb(w.above_ask),
    )
}

/// The shared title memory line: host texture copies over title memory another copy holds.
pub(crate) fn shared_line(m: &SharedMemory, copies: usize, took_ms: u64) -> String {
    format!(
        "VRAM census, shared title memory (MB): of {} host texture copies, {} lie over title memory a larger copy's overlaps \
         ({} runs): {} MB of textures the title fills, {} MB of textures the host writes (walk {} ms)",
        copies,
        m.copies,
        m.runs,
        mb(m.filled),
        mb(m.written),
        took_ms,
    )
}

/// One walk of the texture table for [`shared_line`] at a time.
#[cfg(windows)]
static WALKING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// [`shared_line`], on a thread of its own: the walk holds the texture table's lock (about a
/// millisecond per 20,000 textures) and works out every copy's console layout after.
#[cfg(windows)]
fn shared_walk() {
    use std::sync::atomic::Ordering::Relaxed;
    if WALKING.swap(true, Relaxed) {
        return;
    }
    let spawned = std::thread::Builder::new().name("vram census".into()).spawn(|| {
        let began = std::time::Instant::now();
        let copies = crate::resource::census_copies();
        let n = copies.len();
        let m = shared_memory(copies);
        tracing::info!("{}", shared_line(&m, n, began.elapsed().as_millis() as u64));
        WALKING.store(false, Relaxed);
    });
    if spawned.is_err() {
        WALKING.store(false, Relaxed);
    }
}

/// The owners counted only here: the swap chain, the view heaps, DLSS as measured.
static OWN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether the census is on (`VICTORY_VRAM_CENSUS=1`), read once.
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_VRAM_CENSUS").is_ok_and(|v| v.trim() == "1"))
}

/// The swap chain was made or resized: `buffers` of `width` x `height` in `format`.
pub(crate) fn swap_chain(width: u32, height: u32, format: u32, buffers: u32) {
    OWN[0].store(swap_chain_bytes(width, height, format, buffers), std::sync::atomic::Ordering::Relaxed);
}

/// A shader-visible descriptor heap of `bytes` was made.
pub(crate) fn view_heap_made(bytes: u64) {
    OWN[1].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
}

/// DLSS's resources across the evaluate that made them: the card's use `before` and `after` it.
/// What it measures is the growth, none if the use fell ([`dlss_grown`]).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn dlss_made(before: u64, after: u64) {
    OWN[2].store(dlss_grown(before, after), std::sync::atomic::Ordering::Relaxed);
}

/// DLSS let go of its resources (the title's upscaler was destroyed).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn dlss_freed() {
    OWN[2].store(0, std::sync::atomic::Ordering::Relaxed);
}

/// The card's use grown from `before` to `after`; 0 if it fell (DLSS let an old set go in the
/// same call, or another thread let memory go).
#[cfg_attr(not(windows), allow(dead_code))]
fn dlss_grown(before: u64, after: u64) -> u64 {
    after.saturating_sub(before)
}

/// Host textures this large and larger are noted for the largest list.
const NOTED_LEAST: u64 = 2 << 20;

/// Host textures noted for the largest list, by their serial: bytes and what they are.
#[cfg(windows)]
static TEXTURES: std::sync::Mutex<std::collections::BTreeMap<u64, (u64, String)>> =
    std::sync::Mutex::new(std::collections::BTreeMap::new());

/// A host texture of `bytes` was made (`resource::HostTexture`), numbered `serial`.
#[cfg(windows)]
pub(crate) fn texture_made(serial: u64, bytes: u64, texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource) {
    if bytes < NOTED_LEAST || !on() {
        return;
    }
    // SAFETY: a live texture.
    let d = unsafe { texture.GetDesc() };
    let what = texture_what(d.Flags.0 as u32, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0 as u32);
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).insert(serial, (bytes, what));
}

/// The host texture numbered `serial`, of `bytes`, was let go.
#[cfg(windows)]
pub(crate) fn texture_gone(serial: u64, bytes: u64) {
    if bytes < NOTED_LEAST || !on() {
        return;
    }
    TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).remove(&serial);
}

/// The owners' bytes now, from the layer's counters.
#[cfg(windows)]
fn parts() -> Vec<(Owner, u64)> {
    use std::sync::atomic::Ordering::Relaxed;
    let filled = crate::resource::KINDS[1].load(Relaxed);
    let tiles = crate::tiles::given_total();
    let [buffers, windows, mapped, arenas, twins] = crate::shadow::census_bytes();
    let [structures, spare] = crate::hwrt::census_bytes();
    Owner::ALL
        .iter()
        .map(|&owner| {
            let bytes = match owner {
                Owner::TexturesFilled => filled,
                Owner::TextureTiles => tiles,
                Owner::TexturesWritten => crate::resource::HOST_TEXTURES[1].load(Relaxed).saturating_sub(filled),
                Owner::AliasedTargets => crate::alias_rt::allocated_bytes(),
                Owner::TextureBlocksFree => crate::pool::texture_room(),
                Owner::TileHeapsFree => crate::tiles::STATS[3].load(Relaxed).saturating_sub(tiles),
                Owner::Buffers => buffers,
                // A sparse card window (`VICTORY_SPARSE_CARD_WINDOWS`) is in `windows` by its
                // whole size, while its copy lives; the card holds its pool's heaps instead
                // (given tiles and slack, until the last reference to its buffer goes).
                Owner::Windows => windows
                    .saturating_sub(crate::shadow::sparse_card_window_bytes())
                    .saturating_add(crate::sparse::card_pool_bytes()),
                Owner::WindowsMapped => mapped,
                Owner::Arenas => arenas,
                Owner::HashTwins => twins,
                Owner::RayStructures => structures,
                Owner::RaySpare => spare,
                Owner::Ahead => crate::ahead::card_kept_bytes(),
                Owner::SwapChain => OWN[0].load(Relaxed),
                Owner::ViewHeaps => OWN[1].load(Relaxed),
                Owner::SharedZeros => crate::texture::shared_zeros_bytes(),
                Owner::DlssMeasured => OWN[2].load(Relaxed),
            };
            (owner, bytes)
        })
        .collect()
}

/// [`Bindless`] now (`now`: ms), from slot eviction's and the shrink's counters.
#[cfg(windows)]
fn bindless(now: u64) -> Bindless {
    use std::sync::atomic::Ordering::Relaxed;
    let at = crate::sampled::COLD_AT_MS.load(Relaxed);
    let [evicting, drawn, _, idle] = crate::resource::SLOT_STATE.each_ref().map(|c| c.load(Relaxed));
    let [pinned, cold, cold_bytes] = crate::sampled::COLD.each_ref().map(|c| c.load(Relaxed));
    let shrink = crate::resource::SHRINK.each_ref().map(|c| c.load(Relaxed));
    Bindless {
        age_ms: (at != 0).then(|| now.saturating_sub(at)),
        evicting: evicting != 0,
        idle,
        drawn,
        pinned,
        cold,
        cold_bytes,
        shrink_on: crate::resource::sampled_shrink(),
        small_now: crate::resource::shrunk_now() as u64,
        shrunk: shrink[0],
        shrunk_bytes: shrink[1],
        grown: [shrink[2], shrink[3], shrink[4]],
    }
}

/// The census line, if it is on and ten seconds have passed since the last; called with the
/// host's five-second lines.
#[cfg(windows)]
pub(crate) fn tick() {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    if !on() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let last = LAST.load(Relaxed);
    if last != 0 && now.saturating_sub(last) < 9_500 {
        return;
    }
    LAST.store(now.max(1), Relaxed);
    let Some([budget, used, _, shared_used]) = crate::host::host().and_then(|h| h.video_memory()) else {
        return;
    };
    let parts = parts();
    let mut all: Vec<Big> =
        TEXTURES.lock().unwrap_or_else(|e| e.into_inner()).values().map(|(bytes, what)| Big { bytes: *bytes, what: what.clone() }).collect();
    let (sides, windows, buffers) = crate::shadow::census_sides(NOTED_LEAST);
    all.extend(sides);
    let swap = OWN[0].load(Relaxed);
    if swap > 0 {
        all.push(Big { bytes: swap, what: "swap chain (all buffers)".into() });
    }
    tracing::info!("{}", line(&parts, budget, used, shared_used, &largest(all, 20)));
    tracing::info!("{}", waste_line(&windows));
    tracing::info!("{}", buffer_line(&buffers));
    tracing::info!("{}", bindless_line(&bindless(now)));
    // Host texture copies over shared title memory: a walk of every title texture, so once a
    // minute (every sixth line), on a thread of its own.
    static LINES: AtomicU64 = AtomicU64::new(0);
    if LINES.fetch_add(1, Relaxed).is_multiple_of(6) {
        shared_walk();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The S14 smoke run's last 5-s report (05:02:18): what its lines named.
    fn smoke() -> Vec<(Owner, u64)> {
        vec![
            (Owner::TexturesFilled, 3_741 * MIB),
            (Owner::TexturesWritten, 1_954 * MIB),
            (Owner::TextureBlocksFree, 732 * MIB),
            (Owner::Buffers, 1_088 * MIB),
            (Owner::Windows, 4_064 * MIB),
            (Owner::Arenas, 80 * MIB),
            (Owner::SwapChain, swap_chain_bytes(2560, 1440, 28, 8)),
        ]
    }

    #[test]
    fn the_rest_is_the_use_less_the_owners() {
        let parts = smoke();
        let (counted, rest) = tally(&parts, 12_855 * MIB);
        assert_eq!(counted, (3_741 + 1_954 + 732 + 1_088 + 4_064 + 80) * MIB + 8 * 14_745_600);
        assert_eq!(rest, 12_855 * MIB as i64 - counted as i64);
        // Owners over the use: a negative rest, not a wrap.
        let (_, under) = tally(&[(Owner::Windows, 5 * MIB)], 3 * MIB);
        assert_eq!(under, -2 * MIB as i64);
        assert_eq!(tally(&[], 0), (0, 0));
        // Saturating, never a panic.
        assert_eq!(tally(&[(Owner::Buffers, u64::MAX), (Owner::Windows, 1)], 0).0, u64::MAX);
    }

    #[test]
    fn the_swap_chain_is_its_buffers_at_their_texel_size() {
        // 2560 x 1440 RGBA8: 14,745,600 bytes, a multiple of 64 KiB (225 of them); eight buffers.
        assert_eq!(swap_chain_bytes(2560, 1440, 28, 8), 8 * 14_745_600);
        // FP16 (composing): twice that.
        assert_eq!(swap_chain_bytes(2560, 1440, 10, 8), 16 * 14_745_600);
        // Rounded up to 64 KiB each.
        assert_eq!(swap_chain_bytes(1, 1, 28, 3), 3 * 65_536);
        assert_eq!(swap_chain_bytes(0, 0, 28, 8), 0);
    }

    #[test]
    fn the_largest_come_first_and_ties_are_stable() {
        let b = |mb: u64, what: &str| Big { bytes: mb * MIB, what: what.into() };
        let all = vec![b(6, "window b"), b(64, "buffer"), b(6, "window a"), b(1, "small"), b(118, "swap chain")];
        let top = largest(all, 3);
        assert_eq!(top, vec![b(118, "swap chain"), b(64, "buffer"), b(6, "window a")]);
        assert!(largest(Vec::new(), 20).is_empty());
    }

    #[test]
    fn the_line_names_every_owner_and_the_rest() {
        let parts = smoke();
        let top = vec![Big { bytes: 6 * MIB, what: "window at 0x1d00000000 of 6.0 MB".into() }];
        let s = line(&parts, 14_419 * MIB, 12_855 * MIB, 2_166 * MIB, &top);
        assert!(s.starts_with("VRAM census (MB): the card's own 12855 in use of a budget of 14419 (DXGI local, 89.2 %)"), "{s}");
        // 3,741 + 1,954 + 732 + 1,088 + 4,064 + 80 + 112.5 (swap chain) = 11,771.5 MB counted.
        assert!(s.contains("counted by owner 11772, not counted 1084 (8.4 % of the use);"), "{s}");
        assert!(s.contains(" textures_filled=3741 textures_written=1954 texture_blocks_free=732 buffers=1088 windows=4064 rt_arenas=80 swap_chain=113;"), "{s}");
        assert!(s.ends_with("the PC's shared with the card 2166 in use; largest 1: 6.0 window at 0x1d00000000 of 6.0 MB"), "{s}");
        // Counted over the use: the rest says so with its sign.
        let over = line(&[(Owner::Windows, 10 * MIB)], 20 * MIB, 4 * MIB, 0, &[]);
        assert!(over.contains("counted by owner 10, not counted -6 (-150.0 % of the use);"), "{over}");
        assert!(over.ends_with("largest 0:"), "{over}");
    }

    /// What DLSS is counted as: the growth across the evaluate that made its resources.
    #[test]
    fn dlss_is_the_growth_across_its_evaluate() {
        assert_eq!(dlss_grown(12_000 * MIB, 12_180 * MIB), 180 * MIB);
        assert_eq!(dlss_grown(12_180 * MIB, 12_000 * MIB), 0);
        assert_eq!(dlss_grown(0, 0), 0);
    }

    #[test]
    fn every_owner_has_its_own_key() {
        let mut keys: Vec<_> = Owner::ALL.iter().map(|o| o.key()).collect();
        keys.sort_unstable();
        keys.dedup();
        assert_eq!(keys.len(), Owner::ALL.len());
    }

    #[test]
    fn a_texture_says_what_it_is() {
        assert_eq!(texture_what(0x1, 1706, 960, 1, 1, 10), "target texture 1706x960x1 1 levels format 10");
        assert_eq!(texture_what(0x2 | 0x4, 2560, 1440, 1, 1, 40), "depth texture 2560x1440x1 1 levels format 40");
        assert_eq!(texture_what(0x4, 512, 512, 6, 10, 2), "UAV texture 512x512x6 10 levels format 2");
        assert_eq!(texture_what(0, 4096, 4096, 1, 13, 98), "texture 4096x4096x1 13 levels format 98");
    }

    #[test]
    fn copies_over_shared_title_memory_count_all_but_the_largest_of_each_run() {
        // (title address, title bytes, host bytes, written by the host)
        let copies = vec![
            // Two targets the console puts in one place, and a third over the second's end.
            (0x1000_0000, 16 * MIB, 16 * MIB, true),
            (0x1000_0000, 8 * MIB, 8 * MIB, true),
            (0x1080_0000, 16 * MIB, 32 * MIB, true),
            // A texture alone.
            (0x2000_0000, 4 * MIB, 4 * MIB, false),
            // One texture's memory with two descriptions: the larger copy stays.
            (0x3000_0000, 2 * MIB, 2 * MIB, false),
            (0x3000_0000, 2 * MIB, 3 * MIB, false),
            // Touching, not overlapping: no run.
            (0x3020_0000, MIB, MIB, false),
            // No host bytes (an alias) or no title bytes: left out.
            (0x3020_0000, MIB, 0, false),
            (0x4000_0000, 0, MIB, false),
        ];
        let m = shared_memory(copies);
        assert_eq!(m, SharedMemory { copies: 3, filled: 2 * MIB, written: 24 * MIB, runs: 2 });
        // Equal copies: one stays, whichever order they come in.
        let twins = vec![(0x5000_0000, MIB, MIB, false), (0x5000_0000, MIB, MIB, false)];
        assert_eq!(shared_memory(twins), SharedMemory { copies: 1, filled: MIB, written: 0, runs: 1 });
        assert_eq!(shared_memory(Vec::new()), SharedMemory::default());
    }

    #[test]
    fn the_waste_lines_say_what_each_switch_would_not_make() {
        let w = WindowWaste {
            windows: 900,
            bytes: 4_064 * MIB,
            never_copied: 1_500 * MIB,
            below_ask: 1_200 * MIB,
            below_unsized: 1_000 * MIB,
            above_ask: 300 * MIB,
        };
        assert_eq!(
            waste_line(&w),
            "VRAM census, waste (MB): windows on the card 900 (4064 MB): never copied from title memory 1500, below the lowest ask 1200 \
             (of which asked without a length 1000: VICTORY_WINDOW_TAILS=1), past the 1 MiB line above the highest ask 300 (VICTORY_WINDOW_KB=1024)"
        );
        let m = SharedMemory { copies: 3, filled: 2 * MIB, written: 24 * MIB, runs: 2 };
        assert_eq!(
            shared_line(&m, 41_826, 7),
            "VRAM census, shared title memory (MB): of 41826 host texture copies, 3 lie over title memory a larger copy's overlaps \
             (2 runs): 2 MB of textures the title fills, 24 MB of textures the host writes (walk 7 ms)"
        );
    }

    #[test]
    fn title_buffers_count_their_rounding_to_64_kib() {
        let mut b = BufferSlack::default();
        // The smoke run's two common sizes and one large buffer.
        b.add(64 << 10, 4096);
        b.add(64 << 10, 1040);
        b.add(192 << 10, 130 << 10);
        assert_eq!(
            b,
            BufferSlack {
                buffers: 3,
                bytes: 320 << 10,
                data: 4096 + 1040 + (130 << 10),
                small: 2,
                small_bytes: 128 << 10,
                small_data: 4096 + 1040,
            }
        );
        // 1,415 of 4 KiB and 1,400 of 1,040 bytes: 176 MiB of sides for 7 MiB (MB here are MiB).
        let mut smoke = BufferSlack::default();
        (0..1_415).for_each(|_| smoke.add(64 << 10, 4096));
        (0..1_400).for_each(|_| smoke.add(64 << 10, 1040));
        smoke.add(1 << 30, 1 << 30);
        assert_eq!(
            buffer_line(&smoke),
            "VRAM census, title buffers (MB): 2816 on the card in 1200 MB holding 1031 MB of title memory (169 MB of rounding to 64 KiB); \
             of them 2815 under 64 KiB in 176 MB holding 7 MB"
        );
    }

    #[test]
    fn off_unless_asked() {
        // The switch is read once from the process; in the test process it is unset.
        if std::env::var_os("VICTORY_VRAM_CENSUS").is_none() {
            assert!(!on());
        }
    }

    #[test]
    fn the_bindless_line_says_what_slot_eviction_saw_and_what_was_shrunk() {
        // No look yet, the switch off: only that.
        let none = bindless_line(&Bindless::default());
        assert_eq!(
            none,
            "VRAM census, bindless textures (MB): slot eviction has not looked yet (it looks only while the card is over its line)"
        );
        // The smoke run's gameplay look (median), with a cold part.
        let mut b = Bindless {
            age_ms: Some(4_600),
            evicting: true,
            idle: 35_430,
            drawn: 2_100,
            pinned: 32_814,
            cold: 20_000,
            cold_bytes: 1_500 * MIB + MIB / 2,
            ..Bindless::default()
        };
        let off = bindless_line(&b);
        assert_eq!(
            off,
            "VRAM census, bindless textures (MB): slot eviction's last look 4 s ago (now evicting): 35430 idle-looking texture copies, \
             2100 kept as a table showed them, 32814 shown by a slot it may not take; of those, 20000 marked by no shader within \
             the idle time: 1501 MB"
        );
        // On: the shrink's counts follow.
        b.shrink_on = true;
        b.small_now = 900;
        b.shrunk = 1_000;
        b.shrunk_bytes = 700 * MIB;
        b.grown = [80, 15, 5];
        let on = bindless_line(&b);
        assert!(on.starts_with(&off));
        assert!(on.ends_with(
            "; made small for that (VICTORY_SAMPLED_SHRINK=1): 900 now; since the start 1000 from 700 MB of copies, \
             grown again 80 on a shader's mark, 15 on a look or a later view, 5 with the switch off"
        ));
        // Turned off live with textures shrunk before: still said, with =0.
        b.shrink_on = false;
        assert!(bindless_line(&b).contains("(VICTORY_SAMPLED_SHRINK=0): 900 now"));
    }
}
