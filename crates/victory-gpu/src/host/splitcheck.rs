//! `VICTORY_SPLIT_CHECK=1` (live, off by default): a diagnostic of the ways a submission
//! published by `VICTORY_SUBMIT_SPLIT` (on by default) can be recorded by the sending thread
//! against state its take on the line's thread did not see. It only counts; nothing that is
//! sent changes.
//!
//! Between a published submission's take ([`Host::card_take`]) and its recording by the sender
//! ([`Host::card_record`]), the line's thread goes on preparing the next submissions: their
//! refreshes write the copies' CPU sides, and their takes may give a copy its "before" hashes.
//! Two things the sender reads then are not what the take saw:
//!
//! - **Without memory of its own for its sends** (`send::take` gave none) and without a shared
//!   staging side, the sender reads the copy's CPU side itself (`snapshot_card_ranges`). If a
//!   later submission's refresh wrote those ranges meanwhile, this submission sends the later
//!   one's bytes. Counted: copies so read, and of them those whose bytes in the taken ranges
//!   are not the bytes the take saw (a hash of both).
//! - **"Before" hashes made after the take** (`Shadow::card_make_before`, a `OnceLock`, by a
//!   later take): the sender's reads of whether a copy has them (the transition for the sends,
//!   the hash passes) disagree with what the take decided. Counted: copies that had none at the
//!   take and have them at the recording.
//!
//! Reference: the review `analysis/inspect-new-layers-20261203.md`, row P1 (another layer
//! switched its split off after rare wrong frames and lists these cases). Written for this
//! layer's own split; the cases are checked where this layer's sender reads them.
//!
//! The count is logged once a second on the frame-rate line (target `victory_gpu::host`).

use std::sync::atomic::{AtomicU64, Ordering};

/// `VICTORY_SPLIT_CHECK=1`, live.
pub(super) fn on() -> bool {
    crate::asked_for!("VICTORY_SPLIT_CHECK")
}

/// Since the last line: published submissions checked, copies the sender reads itself (no
/// memory of their own), of them changed since the take, copies whose "before" hashes came
/// after the take.
static COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// What a published submission's take saw, keyed by copy (its `Arc`'s address).
#[derive(Default, Debug)]
pub(super) struct Seen {
    /// Each copy the take named (sent, declared or looked at): whether it had its hashes.
    befores: Vec<(usize, bool)>,
    /// Each copy the sender will read itself: the hash of its taken ranges' bytes then.
    bytes: Vec<(usize, u64)>,
}

impl Seen {
    pub(super) fn before(&mut self, key: usize, has: bool) {
        if !self.befores.iter().any(|b| b.0 == key) {
            self.befores.push((key, has));
        }
    }

    pub(super) fn bytes(&mut self, key: usize, hash: u64) {
        self.bytes.push((key, hash));
    }
}

/// What a comparison found.
#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
pub(super) struct Found {
    /// Copies the sender read itself.
    pub(super) own_none: u64,
    /// Of them, changed since the take.
    pub(super) changed: u64,
    /// Copies whose hashes came after the take.
    pub(super) befores: u64,
}

/// `seen` against now: `has_before(key)` and `hash_now(key)` (`None`: the copy is gone, not
/// counted).
pub(super) fn compare(seen: &Seen, has_before: impl Fn(usize) -> bool, hash_now: impl Fn(usize) -> Option<u64>) -> Found {
    let mut found = Found::default();
    for &(key, had) in &seen.befores {
        if !had && has_before(key) {
            found.befores += 1;
        }
    }
    for &(key, then) in &seen.bytes {
        let Some(now) = hash_now(key) else {
            continue;
        };
        found.own_none += 1;
        if now != then {
            found.changed += 1;
        }
    }
    found
}

/// Adds one checked submission's `found` to the counts.
pub(super) fn count(found: Found) {
    COUNTS[0].fetch_add(1, Ordering::Relaxed);
    COUNTS[1].fetch_add(found.own_none, Ordering::Relaxed);
    COUNTS[2].fetch_add(found.changed, Ordering::Relaxed);
    COUNTS[3].fetch_add(found.befores, Ordering::Relaxed);
}

/// A 64-bit hash of the bytes of `ranges`, read in pieces by `read(at, into)`.
pub(super) fn hash_ranges(ranges: &[(usize, usize)], mut read: impl FnMut(usize, &mut [u8])) -> u64 {
    const PIECE: usize = 64 << 10;
    let mut buffer = vec![0u8; ranges.iter().map(|&(a, b)| b.saturating_sub(a)).max().unwrap_or(0).min(PIECE)];
    // FNV-1a over 8-byte words, then the tail byte by byte; each range's offsets go in too.
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |v: u64, h: &mut u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    for &(a, b) in ranges {
        mix(a as u64, &mut h);
        mix(b as u64, &mut h);
        let mut at = a;
        while at < b {
            let n = (b - at).min(PIECE);
            let piece = &mut buffer[..n];
            read(at, piece);
            let mut words = piece.chunks_exact(8);
            for w in &mut words {
                mix(u64::from_le_bytes(w.try_into().unwrap_or([0; 8])), &mut h);
            }
            for &byte in words.remainder() {
                mix(u64::from(byte), &mut h);
            }
            at += n;
        }
    }
    h
}

/// Once a second, on the frame-rate line: the counts since the last one (while the switch is
/// on, or if anything was counted).
pub(super) fn line() {
    let [checked, own_none, changed, befores] = [0, 1, 2, 3].map(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    if checked == 0 && !on() {
        return;
    }
    tracing::info!(
        "split-send check this second (VICTORY_SPLIT_CHECK): {checked} published submissions checked; {own_none} copies \
         read by the sending thread itself (no memory of their own), {changed} of them changed since the take; \
         {befores} copies given their before hashes after the take"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_from(bytes: &[u8]) -> impl FnMut(usize, &mut [u8]) + '_ {
        move |at, into| into.copy_from_slice(&bytes[at..at + into.len()])
    }

    /// A take, then the line's thread preparing the next submission (`write`), then the
    /// recording: what the check finds.
    fn split(mut cpu: Vec<u8>, ranges: &[(usize, usize)], had: bool, write: impl FnOnce(&mut Vec<u8>, &mut bool)) -> Found {
        let key = 0x1000;
        let mut seen = Seen::default();
        seen.before(key, had);
        seen.bytes(key, hash_ranges(ranges, read_from(&cpu)));
        let mut has = had;
        write(&mut cpu, &mut has);
        compare(&seen, |k| k == key && has, |k| (k == key).then(|| hash_ranges(ranges, read_from(&cpu))))
    }

    #[test]
    fn a_safe_split_counts_nothing_changed() {
        let cpu: Vec<u8> = (0..300_000u32).map(|i| i as u8).collect();
        let ranges = [(16, 4096), (70_000, 200_001)];
        // The next submission writes elsewhere and makes no hashes for this copy.
        let found = split(cpu, &ranges, false, |cpu, _| cpu[250_000] ^= 0xff);
        assert_eq!(found, Found { own_none: 1, changed: 0, befores: 0 });
    }

    #[test]
    fn a_later_refresh_of_the_taken_bytes_is_counted() {
        let cpu: Vec<u8> = (0..300_000u32).map(|i| (i * 7) as u8).collect();
        let ranges = [(16, 4096), (70_000, 200_001)];
        // The next submission's refresh writes one byte in the second range, past a 64 KiB piece.
        let found = split(cpu, &ranges, true, |cpu, _| cpu[200_000] ^= 1);
        assert_eq!(found, Found { own_none: 1, changed: 1, befores: 0 });
    }

    #[test]
    fn hashes_made_after_the_take_are_counted() {
        let cpu = vec![0u8; 4096];
        let found = split(cpu, &[(0, 4096)], false, |_, has| *has = true);
        assert_eq!(found, Found { own_none: 1, changed: 0, befores: 1 });
        // Had them at the take already: not counted.
        let found = split(vec![0u8; 4096], &[(0, 4096)], true, |_, has| *has = true);
        assert_eq!(found.befores, 0);
    }

    #[test]
    fn a_copy_gone_by_the_recording_is_not_counted() {
        let mut seen = Seen::default();
        seen.bytes(1, 5);
        assert_eq!(compare(&seen, |_| false, |_| None), Found::default());
    }

    #[test]
    fn the_hash_sees_range_bounds_and_tails() {
        let bytes: Vec<u8> = (0..100u8).collect();
        let a = hash_ranges(&[(0, 13)], read_from(&bytes));
        let b = hash_ranges(&[(0, 12)], read_from(&bytes));
        let c = hash_ranges(&[(1, 14)], read_from(&bytes));
        assert_ne!(a, b);
        assert_ne!(a, c);
        assert_eq!(a, hash_ranges(&[(0, 13)], read_from(&bytes)));
    }
}
