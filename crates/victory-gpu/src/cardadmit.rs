//! Card copies of title buffers admitted by the card's room instead of by a fixed cap
//! (on by default; `VICTORY_CARD_BUFFERS_ADAPTIVE=0` turns it off). Only decisions live here, with no
//! D3D12 and no globals, so that they can be tested anywhere: `crate::shadow` feeds them the
//! card's numbers and does what they say.
//!
//! Without the switch a title buffer's copy gets a side in the card's memory while the copies
//! there hold under `VICTORY_CARD_BUFFERS_MB` (2,048 MiB on a 16 GB card) and the card is under
//! 97 % of its budget. That cap also counts the system-memory second sides `VICTORY_CARD_ALL`
//! gives the copies it turned down, and a copy turned down is never asked again. In the gameplay
//! of the owner's 2026-12-01 05:28 run, 441 copies (2,686 MB) had their GPU-visible side in the
//! PC's memory, and so did their file mirrors. Meanwhile the card used 11.4 GB of a 13.5 GB budget.
//!
//! With the switch:
//! - [`admit`]: a copy goes to the card while the card's use with it stays under [`line`]. That
//!   is the texture queue's own line (`resource::room_line`), less the room kept for render
//!   targets (`resource::targets_room_kept`) and a margin. The fixed cap becomes a ceiling,
//!   [`most`], that counts only device-local copies. What today's rule admits is still admitted
//!   (the floor: 97 % of the budget and the fixed cap, counted on device-local copies only), so
//!   the world-load burst, which today's rule lets into the room kept for targets, gets no less.
//! - [`Gauge`]: under VRAM pressure (near or over the budget, or textures that slot eviction let
//!   go coming back at once) admissions stop for a while ([`Pressure::Hold`]). A budget the
//!   system cuts lowers [`line`] at once, as each admission reads the budget anew.
//!   Under sustained pressure the coldest card copies may go back to the PC ([`Pressure::Shed`]).
//! - [`pick`]: copies that were turned down, and that nothing holds now, are let go a few at a
//!   time while the card has room for them. The next ask makes them again, through [`admit`].
//! - Textures first ([`Settings::texture_reserve`], [`Settings::yield_to_textures`], on by
//!   default): copies past today's rule leave `VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_MB` (512)
//!   under the texture queue's line to textures, and none are admitted while the queue has no room
//!   or makes textures from their small levels ([`Pressure::Yield`]). What today's rule admits is
//!   still admitted. `VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_MB=0` with `..._TEXTURES_YIELD=0` is
//!   `7ed2584`'s rule.
//! - [`way`], [`pick_both`]: with `VICTORY_CARD_BUFFERS_ADAPTIVE_MOVE=1`, turned-down copies a
//!   descriptor slot or a list holds are moved as well: taken over, as `grow` takes over windows,
//!   and kept until nothing shows them, while the next ask makes the new copy.
#![cfg_attr(not(windows), allow(dead_code))]

/// One MiB.
pub(crate) const MIB: u64 = 1 << 20;

/// What the switch and its helpers say, read once at launch ([`settings_from`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    /// Left free under the texture queue's line, beyond the room kept for targets
    /// (`VICTORY_CARD_BUFFERS_ADAPTIVE_MARGIN_MB`, 256 by default).
    pub margin: u64,
    /// The most bytes of device-local card copies (`VICTORY_CARD_BUFFERS_ADAPTIVE_MOST_MB`; unset:
    /// half the budget, see [`most`]).
    pub most: Option<u64>,
    /// How near the budget the card's use may be before admissions stop
    /// (`VICTORY_CARD_BUFFERS_ADAPTIVE_HOLD_MB`, 256 by default).
    pub hold_margin: u64,
    /// How long admissions stay stopped after the last sign of pressure, in milliseconds
    /// (`VICTORY_CARD_BUFFERS_ADAPTIVE_HOLD_MS`, 10,000 by default).
    pub hold_ms: u64,
    /// Whether admissions also stop while slot eviction is letting textures go, not only when
    /// they come back at once (`VICTORY_CARD_BUFFERS_ADAPTIVE_YIELD=1`; off: textures that are
    /// idle give way to buffer copies).
    pub yield_to_eviction: bool,
    /// How many textures back within slot eviction's "too soon" time in one look count as
    /// thrash (`VICTORY_CARD_BUFFERS_ADAPTIVE_THRASH`, 8 by default).
    pub thrash: u64,
    /// The most bytes of turned-down copies let go per pass to be asked again
    /// (`VICTORY_CARD_BUFFERS_ADAPTIVE_RETRY_MB`, 256 by default; 0: never asked again).
    pub retry_bytes: u64,
    /// How long a turned-down copy must not have been asked for before it is let go to be asked
    /// again, in milliseconds (`VICTORY_CARD_BUFFERS_ADAPTIVE_RETRY_IDLE_MS`, 2,000 by default).
    pub retry_idle_ms: u64,
    /// The most bytes of card copies let go per pass under [`Pressure::Shed`], to be made again in
    /// the PC's memory (`VICTORY_CARD_BUFFERS_ADAPTIVE_DEMOTE_MB`; 0, the default: none).
    pub demote_bytes: u64,
    /// Whether what today's rule admits is admitted too ([`Card::floor_line`], [`Card::floor_most`];
    /// `VICTORY_CARD_BUFFERS_ADAPTIVE_FLOOR=0`: the line alone).
    pub floor: bool,
    /// Whether turned-down copies that a descriptor slot or a list holds are moved too
    /// (`VICTORY_CARD_BUFFERS_ADAPTIVE_MOVE=1`; off by default): taken over as `grow` takes over
    /// windows, the old copy kept until no slot shows it ([`way`]).
    pub move_held: bool,
    /// Whether windows of title memory outside buffers follow the card's room too, instead of
    /// `VICTORY_CARD_WINDOWS_MB`'s fixed cap (2,560 MiB on a 16 GB card) and their own line
    /// (`VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS=0`: they keep today's rule). Their cap, not the
    /// title buffers', is what keeps most GPU sides in the PC's memory: `VICTORY_CARD_BUFFERS_MB=4096`
    /// moved nothing (run 20261201-083113-nb-X-cardbuf4096).
    pub windows: bool,
    /// Until the system has cut the budget once (it does so at the world's first frame, 15,229 to
    /// 13,429 MB on the RTX 5070 Ti) and while room is still kept for render targets, the line is
    /// drawn from the first budget less this ([`planned_budget`]), so that what the world-load burst
    /// admits still fits once the budget is cut (`VICTORY_CARD_BUFFERS_ADAPTIVE_CUT_MB`, 1,792 by
    /// default; 0: the budget as it is).
    pub cut_reserve: u64,
    /// Room under the texture queue's line that copies past today's rule (the floor) leave to
    /// textures (`VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_MB`, 512 by default; 0: none, as in
    /// `7ed2584`). Copies and textures weigh the card's use against the same line (`line` here is
    /// the queue's line less targets and a margin as large as the queue's face headroom), so
    /// without it the first to ask wins: in the S14 landing smoke run (2026-12-02 05:55) windows
    /// went 1,902 MB past their fixed cap in the world-load burst, the texture queue reached "no
    /// room, new textures wait" 23 s later with 4,258 MB of windows on the card, and 911 textures
    /// were made from their small levels within five seconds.
    pub texture_reserve: u64,
    /// Whether copies past the floor stop while textures are short of room
    /// ([`Pressure::Yield`]): the texture queue says no room, or textures were made from their
    /// small levels since the last look (`VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_YIELD=0`: they do
    /// not, as in `7ed2584`). What today's rule admits is still admitted.
    pub yield_to_textures: bool,
    /// Whether windows (`VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS`) yield too
    /// (`VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS_YIELD=1`: they do, as in `fb7fdac`..`b4704ea`;
    /// `=0`: they do not, and weigh only [`Settings::texture_reserve`]). Unset, it follows
    /// `VICTORY_SPARSE_CARD_WINDOWS`: off while sparse card windows are on (their default since the
    /// s20 test window, measured as that pair: -1.6 GiB game private commit, no frame cost), on
    /// with `VICTORY_SPARSE_CARD_WINDOWS=0`, so that one switch rolls the pair back. A window turned
    /// down is not asked again while it is used (`card_reask` asks title buffers alone; only
    /// `VICTORY_CARD_WINDOWS_LATE` gives one-sided windows a side later), so one turned down in the
    /// world-load burst's few seconds of Yield can stay in the PC's memory, read over the bus, for
    /// the whole session ([`for_windows`]). With it off, windows may take the room under the line
    /// during Yield while title buffers get only the floor, so title buffers asked again after the
    /// burst find less room: the trade is windows (larger, read more) over title buffers. It does
    /// nothing with `VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_YIELD=0` (no Yield is ever reported).
    pub windows_yield: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            margin: 256 * MIB,
            most: None,
            hold_margin: 256 * MIB,
            hold_ms: 10_000,
            yield_to_eviction: false,
            thrash: 8,
            retry_bytes: 256 * MIB,
            retry_idle_ms: 2_000,
            demote_bytes: 0,
            floor: true,
            move_held: false,
            windows: true,
            cut_reserve: 1792 * MIB,
            texture_reserve: 512 * MIB,
            yield_to_textures: true,
            // Sparse card windows are on by default (`VICTORY_SPARSE_CARD_WINDOWS`), and this
            // follows them.
            windows_yield: false,
        }
    }
}

/// The settings, from `get` (an environment lookup): on unless `VICTORY_CARD_BUFFERS_ADAPTIVE=0`;
/// `None` with the switch at `0`.
pub(crate) fn settings_from(get: impl Fn(&str) -> Option<String>) -> Option<Settings> {
    if get("VICTORY_CARD_BUFFERS_ADAPTIVE").is_some_and(|v| v.trim() == "0") {
        return None;
    }
    let num = |name: &str| get(name).and_then(|v| v.trim().parse::<u64>().ok());
    let d = Settings::default();
    Some(Settings {
        margin: num("VICTORY_CARD_BUFFERS_ADAPTIVE_MARGIN_MB").map_or(d.margin, |mb| mb.min(8192) * MIB),
        most: num("VICTORY_CARD_BUFFERS_ADAPTIVE_MOST_MB").map(|mb| mb.saturating_mul(MIB)),
        hold_margin: num("VICTORY_CARD_BUFFERS_ADAPTIVE_HOLD_MB").map_or(d.hold_margin, |mb| mb.min(4096) * MIB),
        hold_ms: num("VICTORY_CARD_BUFFERS_ADAPTIVE_HOLD_MS").map_or(d.hold_ms, |ms| ms.min(600_000)),
        yield_to_eviction: get("VICTORY_CARD_BUFFERS_ADAPTIVE_YIELD").is_some_and(|v| v.trim() == "1"),
        thrash: num("VICTORY_CARD_BUFFERS_ADAPTIVE_THRASH").map_or(d.thrash, |n| n.max(1)),
        retry_bytes: num("VICTORY_CARD_BUFFERS_ADAPTIVE_RETRY_MB").map_or(d.retry_bytes, |mb| mb.min(4096) * MIB),
        retry_idle_ms: num("VICTORY_CARD_BUFFERS_ADAPTIVE_RETRY_IDLE_MS").map_or(d.retry_idle_ms, |ms| ms.min(600_000)),
        demote_bytes: num("VICTORY_CARD_BUFFERS_ADAPTIVE_DEMOTE_MB").map_or(d.demote_bytes, |mb| mb.min(4096) * MIB),
        floor: get("VICTORY_CARD_BUFFERS_ADAPTIVE_FLOOR").is_none_or(|v| v.trim() != "0"),
        move_held: get("VICTORY_CARD_BUFFERS_ADAPTIVE_MOVE").is_some_and(|v| v.trim() == "1"),
        windows: get("VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS").is_none_or(|v| v.trim() != "0"),
        cut_reserve: num("VICTORY_CARD_BUFFERS_ADAPTIVE_CUT_MB").map_or(d.cut_reserve, |mb| mb.min(8192) * MIB),
        texture_reserve: num("VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_MB").map_or(d.texture_reserve, |mb| mb.min(8192) * MIB),
        yield_to_textures: get("VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_YIELD").is_none_or(|v| v.trim() != "0"),
        windows_yield: match get("VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS_YIELD") {
            Some(v) => v.trim() != "0",
            // Unset: off while sparse card windows are on (`crate::sparse::card_windows_on`'s
            // reading: on unless exactly `0`), on with them off.
            None => get("VICTORY_SPARSE_CARD_WINDOWS").is_some_and(|v| v == "0"),
        },
    })
}

/// The card's numbers an admission is weighed against, all in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Card {
    /// The budget the system gives the process (DXGI local `Budget`).
    pub budget: u64,
    /// The card's memory in use by the process (DXGI local `CurrentUsage`).
    pub used: u64,
    /// The texture queue's line for this budget (`resource::room_line`).
    pub room_line: u64,
    /// What the texture queue keeps for render targets not made yet, as card copies weigh it
    /// (`resource::targets_room_kept_for_copies`: the peak's room unsettled).
    pub targets_kept: u64,
    /// Device-local card copies of title buffers alive now (not `CARD_ALL`'s system sides).
    pub copies: u64,
    /// Today's rule, the floor ([`Settings::floor`]): the card's use with a copy may come up to
    /// this (97 % of the budget, or 80 % with `VICTORY_CARD_ROOM_FOR_BUFFERS=0`)...
    pub floor_line: u64,
    /// ...while the device-local copies with it stay within this (`VICTORY_CARD_BUFFERS_MB`'s
    /// cap, 2,048 MiB on a 16 GB card).
    pub floor_most: u64,
}

/// How far under the first budget a budget must be to count as the system's cut ([`is_cut`]).
pub(crate) const CUT_SEEN: u64 = 512 * MIB;

/// Whether `budget` is a cut of `first`, the first budget seen: [`CUT_SEEN`] or more under it.
pub(crate) fn is_cut(first: u64, budget: u64) -> bool {
    first > 0 && budget.saturating_add(CUT_SEEN) <= first
}

/// The budget [`Card::budget`] and [`Card::room_line`] are drawn from: the budget now, but while
/// the system has not cut it yet (`cut_seen`) and room is still kept for render targets
/// (`targets_kept` > 0, the world loading), no more than `first` less [`Settings::cut_reserve`].
/// The copies of the world-load burst are made against the budget of the menus, and the system
/// cuts it at the world's first frame: without this they would fill room that is gone a moment
/// later, and textures would pay for it.
pub(crate) fn planned_budget(s: &Settings, budget: u64, first: u64, cut_seen: bool, targets_kept: u64) -> u64 {
    if cut_seen || first == 0 || targets_kept == 0 {
        return budget;
    }
    budget.min(first.saturating_sub(s.cut_reserve))
}

/// The card's use, with a new copy, may come up to this ([`admit`]): the texture queue's line
/// less the room kept for targets, the margin, and the room left to textures
/// ([`Settings::texture_reserve`]).
pub(crate) fn line(s: &Settings, c: &Card) -> u64 {
    c.room_line.saturating_sub(c.targets_kept).saturating_sub(s.margin).saturating_sub(s.texture_reserve)
}

/// The most bytes of device-local card copies: the setting, or half the budget.
pub(crate) fn most(s: &Settings, budget: u64) -> u64 {
    s.most.unwrap_or(budget / 2)
}

/// What [`admit`] says of a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// To the card.
    Admit,
    /// The card's use with it would pass [`line`].
    Budget,
    /// The device-local copies with it would pass [`most`].
    Cap,
    /// The card is under pressure ([`Gauge`]): nothing is admitted for now.
    Pressure,
}

/// Whether a copy of `size` bytes goes to the card: what the floor admits ([`floor_admits`]),
/// and what fits under [`line`] and [`most`]. Nothing under pressure, nor without the card's
/// numbers (`None`, e.g. no adapter).
/// While textures are short of room ([`Pressure::Yield`]) only what the floor admits is.
pub(crate) fn admit(s: &Settings, card: Option<&Card>, pressure: Pressure, size: u64) -> Verdict {
    if pressure != Pressure::Calm && pressure != Pressure::Yield {
        return Verdict::Pressure;
    }
    let Some(c) = card else {
        return Verdict::Cap;
    };
    if floor_admits(s, c, size) {
        return Verdict::Admit;
    }
    if pressure == Pressure::Yield {
        return Verdict::Pressure;
    }
    if c.copies.saturating_add(size) > most(s, c.budget) {
        return Verdict::Cap;
    }
    if c.used.saturating_add(size) > line(s, c) {
        return Verdict::Budget;
    }
    Verdict::Admit
}

/// The pressure a window's admission is weighed under: [`Pressure::Yield`] is
/// [`Pressure::Calm`] for windows without [`Settings::windows_yield`] (the texture reserve still
/// applies, through [`line`]); every other pressure is itself.
pub(crate) fn for_windows(s: &Settings, pressure: Pressure) -> Pressure {
    if pressure == Pressure::Yield && !s.windows_yield {
        Pressure::Calm
    } else {
        pressure
    }
}

/// Whether today's rule admits a copy of `size` bytes ([`Settings::floor`]), its cap counted on
/// device-local copies alone.
pub(crate) fn floor_admits(s: &Settings, c: &Card, size: u64) -> bool {
    s.floor && c.used.saturating_add(size) <= c.floor_line && c.copies.saturating_add(size) <= c.floor_most
}

/// The room left for copies now, in bytes (0 under pressure): under [`line`] and [`most`], or
/// under the floor's line and cap if that is more. What turned-down copies may be let go for in
/// one pass ([`pick`]).
///
/// While textures are short of room ([`Pressure::Yield`]): the floor's room alone.
pub(crate) fn room(s: &Settings, c: &Card, pressure: Pressure) -> u64 {
    if pressure != Pressure::Calm && pressure != Pressure::Yield {
        return 0;
    }
    let adaptive = if pressure == Pressure::Yield {
        0
    } else {
        line(s, c).saturating_sub(c.used).min(most(s, c.budget).saturating_sub(c.copies))
    };
    let floor = if s.floor { c.floor_line.saturating_sub(c.used).min(c.floor_most.saturating_sub(c.copies)) } else { 0 };
    adaptive.max(floor)
}

/// How the card stands, as [`Gauge`] judges it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum Pressure {
    /// Copies may be admitted.
    #[default]
    Calm,
    /// None are admitted for now.
    Hold,
    /// None are admitted, and with `demote_bytes` the coldest card copies go back to the PC.
    Shed,
    /// Textures are short of room ([`Settings::yield_to_textures`]): only what the floor, today's
    /// rule, admits is admitted; nothing past it.
    Yield,
}

impl Pressure {
    pub(crate) fn as_u8(self) -> u8 {
        match self {
            Pressure::Calm => 0,
            Pressure::Hold => 1,
            Pressure::Shed => 2,
            Pressure::Yield => 3,
        }
    }

    pub(crate) fn from_u8(n: u8) -> Self {
        match n {
            1 => Pressure::Hold,
            2 => Pressure::Shed,
            3 => Pressure::Yield,
            _ => Pressure::Calm,
        }
    }

    pub(crate) fn name(self) -> &'static str {
        match self {
            Pressure::Calm => "calm",
            Pressure::Hold => "hold",
            Pressure::Shed => "shed",
            Pressure::Yield => "yield to textures",
        }
    }
}

/// What one look at the card sees ([`Gauge::look`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Signals {
    /// DXGI local budget and use, bytes.
    pub budget: u64,
    pub used: u64,
    /// Whether slot eviction is letting textures go (`resource::SLOT_STATE[0]`).
    pub evicting: bool,
    /// Textures slot eviction let go that were made again within its "too soon" time, since the
    /// start (`resource::SLOT_EVICT[4]`): a count that only grows.
    pub back_too_soon: u64,
    /// Whether the texture queue says there is no room for new textures now
    /// (`resource::room_lately`).
    pub textures_short: bool,
    /// Textures made from their small levels for want of room, since the start
    /// (`resource::SMALL_COUNTS[0]`): a count that only grows.
    pub small_made: u64,
}

/// Pressure judged from one look to the next, with a hold that lasts `hold_ms` after the last
/// sign of it, so admissions do not flap at a line.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Gauge {
    /// Whether there was a look before.
    looked: bool,
    /// `back_too_soon` at the last look.
    last_back: u64,
    /// Until when admissions stay stopped, in the caller's milliseconds.
    hold_until: u64,
    /// Looks in a row that saw shedding pressure.
    shed_looks: u32,
    /// `small_made` at the last look.
    last_small: u64,
    /// Until when copies past the floor stay stopped for textures, in the caller's milliseconds.
    yield_until: u64,
    /// What the last look said.
    pub now: Pressure,
}

/// Looks in a row of shedding pressure before [`Pressure::Shed`].
const SHED_LOOKS: u32 = 2;

impl Gauge {
    /// Takes a look at `sig` at `now_ms` and says how the card stands.
    ///
    /// - Shed: the card's use is over the budget, or textures came back too soon (at least
    ///   `thrash` of them since the last look) while eviction is on, for [`SHED_LOOKS`] looks in a
    ///   row.
    /// - Hold: the use is within `hold_margin` of the budget; any texture came back too soon; or,
    ///   with `yield_to_eviction`, slot eviction is on. Admissions then stay stopped `hold_ms`
    ///   after the last such look.
    /// - Yield, with `yield_to_textures`: the texture queue has no room, or textures were made
    ///   from their small levels since the last look. Copies past the floor then stay stopped
    ///   `hold_ms` after the last such look; Hold and Shed come first.
    /// - Calm otherwise. A budget cut alone does not hold: the system cuts it with the world's
    ///   first frame (15,229 to 13,389 MB in the owner's warm run), the very frame the copies are
    ///   made in, and [`line`] follows the budget each admission reads.
    pub(crate) fn look(&mut self, s: &Settings, sig: &Signals, now_ms: u64) -> Pressure {
        // The first look has no "before": what came back, or was made small, before it is not
        // counted as new.
        let back = if self.looked { sig.back_too_soon.saturating_sub(self.last_back) } else { 0 };
        let small = if self.looked { sig.small_made.saturating_sub(self.last_small) } else { 0 };
        self.looked = true;
        self.last_back = sig.back_too_soon;
        self.last_small = sig.small_made;
        let short = s.yield_to_textures && (sig.textures_short || small > 0);
        if short {
            self.yield_until = now_ms.saturating_add(s.hold_ms);
        }
        let over = sig.used > sig.budget;
        let thrash = sig.evicting && back >= s.thrash;
        if over || thrash {
            self.shed_looks = self.shed_looks.saturating_add(1);
        } else {
            self.shed_looks = 0;
        }
        let near = sig.used.saturating_add(s.hold_margin) >= sig.budget;
        let held = near || back > 0 || over || thrash || (s.yield_to_eviction && sig.evicting);
        if held {
            self.hold_until = now_ms.saturating_add(s.hold_ms);
        }
        self.now = if self.shed_looks >= SHED_LOOKS {
            Pressure::Shed
        } else if held || now_ms < self.hold_until {
            Pressure::Hold
        } else if short || now_ms < self.yield_until {
            Pressure::Yield
        } else {
            Pressure::Calm
        };
        self.now
    }
}

/// A copy [`pick`] may let go: its key, bytes, and how long since it was last asked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Candidate<K> {
    pub key: K,
    pub bytes: u64,
    pub idle_ms: u64,
}

/// Of `candidates` (copies nothing holds now), the keys to let go: those idle `idle_ms` or longer,
/// the longest idle first, while their bytes stay within `room` (each must fit: one that does not
/// is passed over for smaller ones behind it). For turned-down copies `room` is [`room`] capped by
/// `retry_bytes`; for demotion it is `demote_bytes`.
pub(crate) fn pick<K: Copy>(mut candidates: Vec<Candidate<K>>, idle_ms: u64, room: u64) -> Vec<K> {
    candidates.retain(|c| c.idle_ms >= idle_ms && c.bytes > 0);
    candidates.sort_by(|a, b| b.idle_ms.cmp(&a.idle_ms).then(b.bytes.cmp(&a.bytes)));
    let mut left = room;
    let mut out = Vec::new();
    for c in candidates {
        if c.bytes <= left {
            left -= c.bytes;
            out.push(c.key);
        }
    }
    out
}

/// What holds a copy turned down for room, as `crate::shadow` sees it under the map's lock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Held {
    /// Something besides the map holds the copy (`Arc`): a list not yet reset, a pass over the
    /// heap that keeps its range; or its CPU side is held elsewhere.
    pub by_lists: bool,
    /// Something holds its GPU-visible buffer: a descriptor slot (`HostHeap::kept`).
    pub by_slots: bool,
    /// Shader writes declared on it wait to be copied back: title memory is older than the copy.
    pub pending: bool,
    /// Shaders were ever declared to write it.
    pub written: bool,
    /// How many times this buffer's copy was moved already ([`MOST_MOVES`]).
    pub moves: u8,
}

/// The most times one title buffer's copy is moved while held: a copy moved and turned down
/// again is not moved round and round.
pub(crate) const MOST_MOVES: u8 = 2;

/// What is done with a turned-down copy when the card has room ([`way`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Way {
    /// Nothing holds it: let go, made again on the next ask ([`pick`]).
    Reask,
    /// Held by a slot or a list: taken over, kept until nothing shows it, made again on the next
    /// ask ([`Settings::move_held`]).
    Move,
    /// Left where it is.
    Stay,
}

/// What [`way`] does with a turned-down copy held as `h` says. Never one whose shader writes are
/// not copied back yet (title memory would be older than it), and never moved if shaders ever
/// wrote it: two copies alive at once may both be read, which is safe only while neither is
/// written (the merge order of two copy backs is not argued here).
pub(crate) fn way(s: &Settings, h: &Held) -> Way {
    if h.pending {
        return Way::Stay;
    }
    if !h.by_lists && !h.by_slots {
        return Way::Reask;
    }
    if s.move_held && !h.written && h.moves < MOST_MOVES { Way::Move } else { Way::Stay }
}

/// [`pick`] for both ways in one pass and one `room`: the copies nothing holds first, those idle
/// `idle_ms` or longer; then, in what is left, the held ones to move, whatever their idle time
/// (a slot shows them, and the takeover keeps what it shows alive).
pub(crate) fn pick_both<K: Copy + PartialEq>(reask: Vec<Candidate<K>>, moved: Vec<Candidate<K>>, idle_ms: u64, room: u64) -> (Vec<K>, Vec<K>) {
    let bytes_of = |cands: &[Candidate<K>], keys: &[K]| -> u64 {
        cands.iter().filter(|c| keys.contains(&c.key)).map(|c| c.bytes).sum()
    };
    let first = pick(reask.clone(), idle_ms, room);
    let left = room.saturating_sub(bytes_of(&reask[..], &first[..]));
    let then = pick(moved, 0, left);
    (first, then)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn env(pairs: &'static [(&'static str, &'static str)]) -> impl Fn(&str) -> Option<String> {
        move |name: &str| -> Option<String> { pairs.iter().find(|pair| pair.0 == name).map(|pair| pair.1.to_owned()) }
    }

    /// The owner's gameplay on the RTX 5070 Ti: budget 13,552 MB, 11,434 MB in use; the texture
    /// queue's line is the budget less 768 MiB; the targets' room is given up once they settle.
    fn gameplay() -> Card {
        let budget = 13_552 * MIB;
        Card {
            budget,
            used: 11_434 * MIB,
            room_line: budget - 768 * MIB,
            targets_kept: 0,
            copies: 1_035 * MIB,
            floor_line: budget / 100 * 97,
            floor_most: 2048 * MIB,
        }
    }

    /// The rule as it was before textures came first (`7ed2584`): no room left to textures, no
    /// yielding. The tests below that pin that rule's numbers use it.
    fn before() -> Settings {
        Settings { texture_reserve: 0, yield_to_textures: false, ..Settings::default() }
    }

    /// The line alone, without today's rule as a floor.
    fn no_floor() -> Settings {
        Settings { floor: false, ..before() }
    }

    #[test]
    fn on_unless_turned_off() {
        assert_eq!(settings_from(env(&[])), Some(Settings::default()));
        assert_eq!(settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE", "0")])), None);
        assert_eq!(settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE", "1")])), Some(Settings::default()));
        assert_eq!(settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE", " 1 ")])), Some(Settings::default()));
        let floorless = settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE", "1"), ("VICTORY_CARD_BUFFERS_ADAPTIVE_FLOOR", "0")]));
        assert_eq!(floorless, Some(Settings { floor: false, ..Settings::default() }));
    }

    #[test]
    fn helpers_are_read_and_bounded() {
        let s = settings_from(env(&[
            ("VICTORY_CARD_BUFFERS_ADAPTIVE", "1"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_MARGIN_MB", "512"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_MOST_MB", "4096"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_HOLD_MB", "99999"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_THRASH", "0"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_YIELD", "1"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_RETRY_MB", "0"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_DEMOTE_MB", "128"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_RETRY_IDLE_MS", "junk"),
        ]))
        .unwrap();
        assert_eq!(s.margin, 512 * MIB);
        assert_eq!(s.most, Some(4096 * MIB));
        assert_eq!(s.hold_margin, 4096 * MIB);
        assert_eq!(s.thrash, 1);
        assert!(s.yield_to_eviction);
        assert_eq!(s.retry_bytes, 0);
        assert_eq!(s.demote_bytes, 128 * MIB);
        assert_eq!(s.retry_idle_ms, Settings::default().retry_idle_ms);
    }

    #[test]
    fn the_line_is_the_texture_line_less_targets_and_margin() {
        let s = no_floor();
        let c = gameplay();
        assert_eq!(line(&s, &c), (13_552 - 768 - 256) * MIB);
        let loading = Card { targets_kept: 3 * GB, ..c };
        assert_eq!(line(&s, &loading), (13_552 - 768 - 256 - 3072) * MIB);
        // Never below zero.
        let tiny = Card { room_line: 100 * MIB, ..c };
        assert_eq!(line(&s, &tiny), 0);
    }

    #[test]
    fn gameplay_has_room_the_fixed_cap_did_not_give() {
        let s = no_floor();
        let c = gameplay();
        // 13,552 - 768 - 256 - 11,434 = 1,094 MB of room now.
        assert_eq!(room(&s, &c, Pressure::Calm), 1_094 * MIB);
        assert_eq!(admit(&s, Some(&c), Pressure::Calm, 64 * MIB), Verdict::Admit);
        assert_eq!(admit(&s, Some(&c), Pressure::Calm, 1_094 * MIB), Verdict::Admit);
        assert_eq!(admit(&s, Some(&c), Pressure::Calm, 1_095 * MIB), Verdict::Budget);
        // The floor: 97 % of 13,552 MB (13,142.x MB) less the use is more room, but its cap,
        // 2,048 MB less the 1,035 MB of device-local copies, is 1,013 MB: the line's 1,094 stays.
        let f = before();
        assert_eq!(room(&f, &c, Pressure::Calm), 1_094 * MIB);
        // With fewer copies on the card the floor gives more, up to its 97 % line.
        let few = Card { copies: 0, ..c };
        assert_eq!(room(&f, &few, Pressure::Calm), (few.floor_line - few.used).min(2048 * MIB));
        assert_eq!(admit(&f, Some(&few), Pressure::Calm, 1_500 * MIB), Verdict::Admit);
        assert_eq!(admit(&s, Some(&few), Pressure::Calm, 1_500 * MIB), Verdict::Budget);
    }

    #[test]
    fn the_floor_admits_what_todays_rule_does_and_counts_card_copies_only() {
        let s = Settings::default();
        // Today: the cap counted CARD_ALL's system sides too (3,721 MB "in the card's memory"),
        // so it was full with 1,035 MB on the card. Here only device-local copies count.
        let c = gameplay();
        assert!(floor_admits(&s, &c, 1_013 * MIB));
        assert!(!floor_admits(&s, &c, 1_014 * MIB));
        assert!(!floor_admits(&no_floor(), &c, MIB));
        // Not past 97 % of the budget: 13,552 MiB / 100 * 97 is 13,145.4 MiB.
        let high = Card { used: 13_100 * MIB, copies: 0, ..c };
        assert!(floor_admits(&s, &high, 45 * MIB));
        assert!(!floor_admits(&s, &high, 46 * MIB));
    }

    #[test]
    fn pressure_admits_nothing() {
        let s = Settings::default();
        // (The floor too.)
        let c = gameplay();
        assert_eq!(admit(&s, Some(&c), Pressure::Hold, MIB), Verdict::Pressure);
        assert_eq!(admit(&s, Some(&c), Pressure::Shed, MIB), Verdict::Pressure);
        assert_eq!(room(&s, &c, Pressure::Hold), 0);
    }

    #[test]
    fn the_ceiling_counts_device_local_copies_only() {
        let s = no_floor();
        // Half of 13,552 MB is 6,776 MB.
        let full = Card { copies: 6_776 * MIB - MIB, used: 0, ..gameplay() };
        assert_eq!(admit(&s, Some(&full), Pressure::Calm, MIB), Verdict::Admit);
        assert_eq!(admit(&s, Some(&full), Pressure::Calm, 2 * MIB), Verdict::Cap);
        let set = Settings { most: Some(2048 * MIB), ..s };
        let c = Card { copies: 2000 * MIB, ..gameplay() };
        assert_eq!(admit(&set, Some(&c), Pressure::Calm, 48 * MIB), Verdict::Admit);
        assert_eq!(admit(&set, Some(&c), Pressure::Calm, 49 * MIB), Verdict::Cap);
        assert_eq!(room(&set, &c, Pressure::Calm), 48 * MIB);
    }

    #[test]
    fn without_the_cards_numbers_nothing_is_admitted() {
        assert_eq!(admit(&Settings::default(), None, Pressure::Calm, MIB), Verdict::Cap);
    }

    #[test]
    fn world_load_keeps_the_targets_room_beyond_the_floor() {
        // At the burst the queue keeps 3 GiB for targets: past the floor, a copy that fits only in
        // that room waits.
        let s = no_floor();
        let c = Card { used: 9_000 * MIB, targets_kept: 3 * GB, ..gameplay() };
        // line = 13,552 - 768 - 3,072 - 256 = 9,456 MB.
        assert_eq!(admit(&s, Some(&c), Pressure::Calm, 456 * MIB), Verdict::Admit);
        assert_eq!(admit(&s, Some(&c), Pressure::Calm, 457 * MIB), Verdict::Budget);
        // The owner's warm run at the burst: 10,429 MB in use of 13,389. The line alone admits
        // nothing; the floor admits what today's rule does, up to its cap.
        let burst = Card {
            budget: 13_389 * MIB,
            used: 10_429 * MIB,
            room_line: (13_389 - 768) * MIB,
            targets_kept: 3 * GB,
            copies: 0,
            floor_line: 13_389 * MIB / 100 * 97,
            floor_most: 2048 * MIB,
        };
        assert_eq!(admit(&s, Some(&burst), Pressure::Calm, 4 * MIB), Verdict::Budget);
        assert_eq!(admit(&Settings::default(), Some(&burst), Pressure::Calm, 4 * MIB), Verdict::Admit);
        assert_eq!(room(&Settings::default(), &burst, Pressure::Calm), 2048 * MIB);
    }

    fn sig(budget_mb: u64, used_mb: u64, evicting: bool, back: u64) -> Signals {
        Signals { budget: budget_mb * MIB, used: used_mb * MIB, evicting, back_too_soon: back, textures_short: false, small_made: 0 }
    }

    #[test]
    fn calm_until_near_the_budget() {
        let s = Settings::default();
        let mut g = Gauge::default();
        assert_eq!(g.look(&s, &sig(13_552, 11_434, false, 0), 0), Pressure::Calm);
        // Eviction alone holds nothing by default: idle textures give way.
        assert_eq!(g.look(&s, &sig(13_552, 11_900, true, 0), 1_000), Pressure::Calm);
        // Within 256 MiB of the budget: hold, and for 10 s after.
        assert_eq!(g.look(&s, &sig(13_552, 13_300, false, 0), 2_000), Pressure::Hold);
        assert_eq!(g.look(&s, &sig(13_552, 12_000, false, 0), 5_000), Pressure::Hold);
        assert_eq!(g.look(&s, &sig(13_552, 12_000, false, 0), 11_999), Pressure::Hold);
        assert_eq!(g.look(&s, &sig(13_552, 12_000, false, 0), 12_000), Pressure::Calm);
    }

    #[test]
    fn yielding_to_eviction_holds_while_it_runs() {
        let s = Settings { yield_to_eviction: true, ..Settings::default() };
        let mut g = Gauge::default();
        assert_eq!(g.look(&s, &sig(13_552, 11_900, true, 0), 0), Pressure::Hold);
    }

    #[test]
    fn a_budget_cut_lowers_the_line_without_holding() {
        let s = Settings::default();
        let mut g = Gauge::default();
        assert_eq!(g.look(&s, &sig(15_229, 3_000, false, 0), 0), Pressure::Calm);
        // The world's first frame: the system cut the budget from 15,229 to 13,389 MB, while
        // the copies are made. Admissions go on, under the lower line.
        assert_eq!(g.look(&s, &sig(13_389, 10_429, false, 0), 1_000), Pressure::Calm);
        let before = Card {
            budget: 15_229 * MIB,
            used: 10_429 * MIB,
            room_line: (15_229 - 768) * MIB,
            targets_kept: 0,
            copies: 0,
            floor_line: 0,
            floor_most: 0,
        };
        let after = Card { budget: 13_389 * MIB, room_line: (13_389 - 768) * MIB, ..before };
        assert_eq!(line(&s, &before) - line(&s, &after), (15_229 - 13_389) * MIB);
        // A cut that leaves the use near the budget holds by that.
        assert_eq!(g.look(&s, &sig(10_600, 10_429, false, 0), 2_000), Pressure::Hold);
    }

    #[test]
    fn textures_back_too_soon_hold_then_shed() {
        let s = Settings::default();
        let mut g = Gauge::default();
        // Counts from before the first look are not new.
        assert_eq!(g.look(&s, &sig(13_552, 11_000, true, 500), 0), Pressure::Calm);
        // One back too soon: hold.
        assert_eq!(g.look(&s, &sig(13_552, 11_000, true, 501), 1_000), Pressure::Hold);
        // Eight or more a look while evicting, twice in a row: shed.
        assert_eq!(g.look(&s, &sig(13_552, 11_000, true, 509), 2_000), Pressure::Hold);
        assert_eq!(g.look(&s, &sig(13_552, 11_000, true, 517), 3_000), Pressure::Shed);
        // A quiet look ends the shedding; the hold lasts its time.
        assert_eq!(g.look(&s, &sig(13_552, 11_000, true, 517), 4_000), Pressure::Hold);
        assert_eq!(g.look(&s, &sig(13_552, 11_000, false, 517), 13_000), Pressure::Calm);
    }

    #[test]
    fn over_the_budget_sheds() {
        let s = Settings::default();
        let mut g = Gauge::default();
        assert_eq!(g.look(&s, &sig(13_552, 13_600, false, 0), 0), Pressure::Hold);
        assert_eq!(g.look(&s, &sig(13_552, 13_600, false, 0), 1_000), Pressure::Shed);
    }

    #[test]
    fn pressure_survives_its_byte() {
        for p in [Pressure::Calm, Pressure::Hold, Pressure::Shed, Pressure::Yield] {
            assert_eq!(Pressure::from_u8(p.as_u8()), p);
        }
        assert_eq!(Pressure::from_u8(9), Pressure::Calm);
    }

    #[test]
    fn pick_takes_the_longest_idle_that_fit() {
        let c = |key, mb, idle_ms| Candidate { key, bytes: mb * MIB, idle_ms };
        let cands = vec![c(1, 100, 5_000), c(2, 300, 60_000), c(3, 50, 1_000), c(4, 200, 9_000), c(5, 0, 99_000)];
        // 3 is not idle long enough; 5 has no bytes.
        assert_eq!(pick(cands.clone(), 2_000, 1 << 40), vec![2, 4, 1]);
        // 2 (300) fits, 4 (200) does not fit the 100 left, 1 (100) does.
        assert_eq!(pick(cands.clone(), 2_000, 400 * MIB), vec![2, 1]);
        assert!(pick(cands.clone(), 2_000, 0).is_empty());
        assert!(pick(Vec::<Candidate<u8>>::new(), 0, 1 << 40).is_empty());
    }

    #[test]
    fn windows_follow_the_room_unless_told_not_to() {
        let on = settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE", "1")])).unwrap();
        assert!(on.windows);
        assert_eq!(on.cut_reserve, 1792 * MIB);
        let off = settings_from(env(&[
            ("VICTORY_CARD_BUFFERS_ADAPTIVE", "1"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS", "0"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_CUT_MB", "99999"),
        ]))
        .unwrap();
        assert!(!off.windows);
        assert_eq!(off.cut_reserve, 8192 * MIB);
        assert_eq!(off, Settings { windows: false, cut_reserve: 8192 * MIB, ..Settings::default() });
    }

    #[test]
    fn the_burst_plans_for_the_budget_cut() {
        let s = Settings::default();
        let first = 15_229 * MIB;
        // Loading (targets' room kept), no cut yet: the first budget less 1,792 MiB.
        assert_eq!(planned_budget(&s, first, first, false, 3 * GB), (15_229 - 1792) * MIB);
        // Never above the budget now.
        assert_eq!(planned_budget(&s, 12_000 * MIB, first, false, 3 * GB), 12_000 * MIB);
        // Once cut, or once the targets settled, or with no reserve: the budget as it is.
        assert_eq!(planned_budget(&s, 13_429 * MIB, first, true, 3 * GB), 13_429 * MIB);
        assert_eq!(planned_budget(&s, first, first, false, 0), first);
        let none = Settings { cut_reserve: 0, ..s };
        assert_eq!(planned_budget(&none, first, first, false, 3 * GB), first);
        // The cut the system makes at the world's first frame is seen; a wobble is not.
        assert!(is_cut(first, 13_429 * MIB));
        assert!(!is_cut(first, 15_000 * MIB));
        assert!(!is_cut(0, 13_429 * MIB));
    }

    /// Windows in the world-load burst of `nb-warm-default` (budget 15,229 MB before the cut,
    /// room kept for targets 3 GiB): today's rule, the floor, is their line (80 % of the budget, as
    /// 89 % less what is kept is lower) and `VICTORY_CARD_WINDOWS_MB`'s 2,560 MiB.
    fn burst_windows(used_mb: u64, copies_mb: u64) -> Card {
        let budget = 15_229 * MIB;
        let plan = planned_budget(&Settings::default(), budget, budget, false, 3 * GB);
        Card {
            budget: plan,
            used: used_mb * MIB,
            room_line: plan - 768 * MIB,
            targets_kept: 3 * GB,
            copies: copies_mb * MIB,
            floor_line: budget / 100 * 80,
            floor_most: 2560 * MIB,
        }
    }

    #[test]
    fn windows_past_their_fixed_cap_go_to_the_card_while_the_burst_has_room() {
        let s = before();
        // Under today's cap: today's rule admits, as before.
        assert_eq!(admit(&s, Some(&burst_windows(9_500, 2_000)), Pressure::Calm, 64 * MIB), Verdict::Admit);
        // At today's cap: the line, drawn from 15,229 - 1,792 MB, less 768 MiB, targets and margin:
        // 13,437 - 768 - 3,072 - 256 = 9,341 MB.
        let at_cap = burst_windows(9_000, 2_560);
        assert_eq!(line(&s, &at_cap), 9_341 * MIB);
        assert_eq!(admit(&s, Some(&at_cap), Pressure::Calm, 64 * MIB), Verdict::Admit);
        assert_eq!(admit(&s, Some(&burst_windows(9_300, 2_560)), Pressure::Calm, 64 * MIB), Verdict::Budget);
        // Today's rule alone turns it down.
        assert!(!floor_admits(&s, &at_cap, 64 * MIB));
    }

    #[test]
    fn windows_in_gameplay_get_the_room_the_cut_budget_leaves() {
        let s = before();
        // After the cut: budget 13,429 MB, 11,300 in use. By default the texture queue keeps half
        // the targets' peak for them in gameplay too (`resource::targets_kept_from_peak`: about
        // 800 MiB of a 1.6 GB peak), so today's line for windows is 89 % of the budget less that
        // (11,951 - 800 = 11,151 MB): every window made in gameplay is turned down today.
        let budget = 13_429 * MIB;
        let c = Card {
            budget,
            used: 11_300 * MIB,
            room_line: budget - 768 * MIB,
            targets_kept: 800 * MIB,
            copies: 2_560 * MIB,
            floor_line: 11_151 * MIB,
            floor_most: 2560 * MIB,
        };
        assert!(!floor_admits(&s, &c, 64 * MIB));
        assert!(!floor_admits(&s, &Card { copies: 0, ..c }, 64 * MIB));
        assert_eq!(line(&s, &c), (13_429 - 768 - 800 - 256) * MIB);
        assert_eq!(admit(&s, Some(&c), Pressure::Calm, 64 * MIB), Verdict::Admit);
        // About 300 MB of room: the reserves (768 MiB, the targets' 800, the margin) are most of
        // the 2 GB between the use and the budget.
        assert_eq!(room(&s, &c, Pressure::Calm), (13_429 - 768 - 800 - 256 - 11_300) * MIB);
        // Held under pressure, as title buffers are.
        assert_eq!(admit(&s, Some(&c), Pressure::Hold, 64 * MIB), Verdict::Pressure);
    }

    #[test]
    fn moving_held_copies_is_asked_for() {
        assert!(!Settings::default().move_held);
        let on = settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE", "1"), ("VICTORY_CARD_BUFFERS_ADAPTIVE_MOVE", "1")])).unwrap();
        assert!(on.move_held);
        assert_eq!(on, Settings { move_held: true, ..Settings::default() });
        // Not with the switch itself turned off.
        assert_eq!(settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE", "0"), ("VICTORY_CARD_BUFFERS_ADAPTIVE_MOVE", "1")])), None);
    }

    #[test]
    fn the_way_of_a_turned_down_copy() {
        let off = Settings::default();
        let on = Settings { move_held: true, ..Settings::default() };
        let free = Held::default();
        let slot = Held { by_slots: true, ..Held::default() };
        let list = Held { by_lists: true, ..Held::default() };
        // Nothing holds it: asked again, switch or not.
        assert_eq!(way(&off, &free), Way::Reask);
        assert_eq!(way(&on, &free), Way::Reask);
        // Held: stays unless moving is asked for.
        assert_eq!(way(&off, &slot), Way::Stay);
        assert_eq!(way(&on, &slot), Way::Move);
        assert_eq!(way(&on, &list), Way::Move);
        // Shader writes waiting, or ever written: stays.
        assert_eq!(way(&on, &Held { pending: true, ..free }), Way::Stay);
        assert_eq!(way(&on, &Held { pending: true, ..slot }), Way::Stay);
        assert_eq!(way(&on, &Held { written: true, ..slot }), Way::Stay);
        // Written but held by nothing: asked again (title memory holds all it holds).
        assert_eq!(way(&on, &Held { written: true, ..free }), Way::Reask);
        // Moved enough already.
        assert_eq!(way(&on, &Held { moves: MOST_MOVES - 1, ..slot }), Way::Move);
        assert_eq!(way(&on, &Held { moves: MOST_MOVES, ..slot }), Way::Stay);
    }

    #[test]
    fn pick_both_shares_one_room() {
        let c = |key, mb, idle_ms| Candidate { key, bytes: mb * MIB, idle_ms };
        let reask = vec![c(1, 100, 5_000), c(2, 50, 100)];
        let moved = vec![c(3, 120, 0), c(4, 60, 30_000), c(5, 200, 10)];
        // 1 is asked again (2 is not idle long enough); 4 then 3 are moved in the 250 left
        // (idle time does not matter to moves, it orders them: 4, 5, 3); 5 (200) does not fit
        // the 190 left after 4, 3 (120) does.
        assert_eq!(pick_both(reask.clone(), moved.clone(), 2_000, 350 * MIB), (vec![1], vec![4, 3]));
        // No room, nothing.
        assert_eq!(pick_both(reask.clone(), moved.clone(), 2_000, 0), (vec![], vec![]));
        // Room for the re-ask alone.
        assert_eq!(pick_both(reask, moved, 2_000, 100 * MIB), (vec![1], vec![]));
    }
    #[test]
    fn textures_first_is_on_by_default_and_both_switches_roll_it_back() {
        let d = Settings::default();
        assert_eq!(d.texture_reserve, 512 * MIB);
        assert!(d.yield_to_textures);
        let off = settings_from(env(&[
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_MB", "0"),
            ("VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_YIELD", "0"),
        ]));
        assert_eq!(off, Some(before()));
        let big = settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE_TEXTURES_MB", "99999")])).unwrap();
        assert_eq!(big.texture_reserve, 8192 * MIB);
        assert!(big.yield_to_textures);
    }

    /// Windows in the S14 landing smoke run at 04:57:28, after the budget cut: 14,473 MB budget,
    /// 12,239 MB in use, the texture queue's line 13,705 MB, 885 MB kept for targets, 4,162 MB of
    /// windows on the card (today's cap 2,560 MiB, so only the adaptive line admits them).
    fn smoke_windows() -> Card {
        Card {
            budget: 14_473 * MIB,
            used: 12_239 * MIB,
            room_line: 13_705 * MIB,
            targets_kept: 885 * MIB,
            copies: 4_162 * MIB,
            floor_line: 13_705 * MIB,
            floor_most: 2560 * MIB,
        }
    }

    #[test]
    fn copies_past_the_floor_leave_room_to_textures() {
        let c = smoke_windows();
        // 7ed2584: the line is 13,705 - 885 - 256 = 12,564 MB, so windows kept coming (they were
        // 4,258 MB five seconds later, when the queue said "no room").
        assert_eq!(line(&before(), &c), 12_564 * MIB);
        assert_eq!(admit(&before(), Some(&c), Pressure::Calm, 64 * MIB), Verdict::Admit);
        // Now 512 MiB under it stays the textures': 12,052 MB, under the use already.
        let s = Settings::default();
        assert_eq!(line(&s, &c), 12_052 * MIB);
        assert_eq!(admit(&s, Some(&c), Pressure::Calm, 64 * MIB), Verdict::Budget);
        assert_eq!(room(&s, &c, Pressure::Calm), 0);
        // What today's rule admits is admitted still: windows under their 2,560 MiB cap.
        let few = Card { copies: 1_000 * MIB, ..c };
        assert_eq!(admit(&s, Some(&few), Pressure::Calm, 64 * MIB), Verdict::Admit);
    }

    fn short(budget_mb: u64, used_mb: u64, textures_short: bool, small_made: u64) -> Signals {
        Signals { textures_short, small_made, ..sig(budget_mb, used_mb, false, 0) }
    }

    #[test]
    fn textures_short_of_room_stop_copies_past_the_floor() {
        let s = Settings::default();
        let mut g = Gauge::default();
        // Small textures made before the first look are not new.
        assert_eq!(g.look(&s, &short(14_473, 12_000, false, 50), 0), Pressure::Calm);
        // The queue says no room: yield, for `hold_ms` after the last such look.
        assert_eq!(g.look(&s, &short(14_473, 12_760, true, 50), 1_000), Pressure::Yield);
        assert_eq!(g.look(&s, &short(14_473, 12_760, false, 50), 10_999), Pressure::Yield);
        assert_eq!(g.look(&s, &short(14_473, 12_760, false, 50), 11_000), Pressure::Calm);
        // Textures made small since the last look: yield too.
        assert_eq!(g.look(&s, &short(14_473, 12_760, false, 961), 12_000), Pressure::Yield);
        // Near the budget, holding comes first.
        assert_eq!(g.look(&s, &short(14_473, 14_300, true, 961), 13_000), Pressure::Hold);
        // Switched off: textures do not stop copies.
        let off = Settings { yield_to_textures: false, ..s };
        let mut g = Gauge::default();
        assert_eq!(g.look(&off, &short(14_473, 12_000, false, 0), 0), Pressure::Calm);
        assert_eq!(g.look(&off, &short(14_473, 12_000, true, 900), 1_000), Pressure::Calm);
    }

    #[test]
    fn yielding_admits_what_the_floor_does_and_nothing_past_it() {
        let s = Settings::default();
        // Title buffers in gameplay: the floor (97 % and 2,048 MiB) admits 1,013 MB more.
        let c = gameplay();
        assert_eq!(admit(&s, Some(&c), Pressure::Yield, 1_013 * MIB), Verdict::Admit);
        assert_eq!(admit(&s, Some(&c), Pressure::Yield, 1_014 * MIB), Verdict::Pressure);
        assert_eq!(room(&s, &c, Pressure::Yield), 1_013 * MIB);
        // Windows past their cap: nothing while yielding, even where the line has room.
        let w = Card { used: 9_000 * MIB, ..smoke_windows() };
        assert_eq!(admit(&s, Some(&w), Pressure::Calm, 64 * MIB), Verdict::Admit);
        assert_eq!(admit(&s, Some(&w), Pressure::Yield, 64 * MIB), Verdict::Pressure);
        assert_eq!(room(&s, &w, Pressure::Yield), 0);
        // Without a floor, yielding admits nothing.
        assert_eq!(admit(&Settings { floor: false, ..s }, Some(&c), Pressure::Yield, MIB), Verdict::Pressure);
    }

    #[test]
    fn windows_may_skip_yield_but_keep_the_texture_reserve() {
        // Off by default since the s20 test window (it follows sparse card windows, on by
        // default); `=1`, or sparse card windows off, turns it back on.
        assert!(!Settings::default().windows_yield);
        let off = settings_from(env(&[])).unwrap();
        assert_eq!(off, Settings::default());
        assert_eq!(settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS_YIELD", "0")])), Some(off));
        let d = settings_from(env(&[("VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS_YIELD", "1")])).unwrap();
        assert_eq!(d, Settings { windows_yield: true, ..off });
        assert_eq!(settings_from(env(&[("VICTORY_SPARSE_CARD_WINDOWS", "0")])), Some(d));
        assert_eq!(settings_from(env(&[("VICTORY_SPARSE_CARD_WINDOWS", "1")])), Some(off));
        // An explicit value wins over the sparse switch, either way.
        let both = env(&[("VICTORY_SPARSE_CARD_WINDOWS", "0"), ("VICTORY_CARD_BUFFERS_ADAPTIVE_WINDOWS_YIELD", "0")]);
        assert_eq!(settings_from(both), Some(off));
        // On: windows yield as title buffers do.
        for p in [Pressure::Calm, Pressure::Hold, Pressure::Shed, Pressure::Yield] {
            assert_eq!(for_windows(&d, p), p);
        }
        // Off: Yield alone becomes Calm; holding and shedding still stop windows.
        assert_eq!(for_windows(&off, Pressure::Yield), Pressure::Calm);
        for p in [Pressure::Calm, Pressure::Hold, Pressure::Shed] {
            assert_eq!(for_windows(&off, p), p);
        }
        // The smoke run's windows past their cap with the line's room: admitted while textures
        // are short only with the switch off...
        let w = Card { used: 9_000 * MIB, ..smoke_windows() };
        assert_eq!(admit(&d, Some(&w), for_windows(&d, Pressure::Yield), 64 * MIB), Verdict::Pressure);
        assert_eq!(admit(&off, Some(&w), for_windows(&off, Pressure::Yield), 64 * MIB), Verdict::Admit);
        // The switch lives in `for_windows` alone: `admit` itself (title buffers) still yields.
        assert_eq!(admit(&off, Some(&w), Pressure::Yield, 64 * MIB), Verdict::Pressure);
        // ...and still not into the texture reserve: at the smoke run's 04:57:28 use the line
        // (room line less targets, face margin and the 512 MiB reserve) is reached.
        let at = smoke_windows();
        assert_eq!(
            admit(&off, Some(&at), for_windows(&off, Pressure::Yield), 64 * MIB),
            admit(&off, Some(&at), Pressure::Calm, 64 * MIB)
        );
        assert_ne!(admit(&off, Some(&at), for_windows(&off, Pressure::Yield), 64 * MIB), Verdict::Admit);
    }
}
