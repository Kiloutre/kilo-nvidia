//! The host DXIL of a translated shader, in a slot that can be emptied once a host pipeline
//! has been made from it (`VICTORY_DROP_DXIL`, on unless `=0`).
//!
//! The driver copies what it needs while `Create*PipelineState` runs, and the translation's
//! bindings are kept apart from its code, so after a pipeline is made the bytes are read again
//! only for another pipeline with the same shader. They are then read back from the shader
//! cache (or translated again where the cache lost them), and must hash to what was let go.
//!
//! Never let go: an override's bytes (`live`), which the cache does not hold under the
//! container's key, and a mesh shader linked to its pixel signature at creation, whose own
//! bytes are not what the pipeline is made of.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, MutexGuard};

/// The bytes let go, as they are read back.
pub(crate) type Bytes = Arc<Vec<u8>>;

/// For the memory lines: times bytes were let go, and how many; times they were read back,
/// how many, and the nanoseconds that took; times they did not come back.
pub(crate) struct Counts {
    dropped: AtomicU64,
    dropped_bytes: AtomicU64,
    reread: AtomicU64,
    reread_bytes: AtomicU64,
    reread_ns: AtomicU64,
    lost: AtomicU64,
}

impl Counts {
    pub(crate) const fn new() -> Self {
        Self {
            dropped: AtomicU64::new(0),
            dropped_bytes: AtomicU64::new(0),
            reread: AtomicU64::new(0),
            reread_bytes: AtomicU64::new(0),
            reread_ns: AtomicU64::new(0),
            lost: AtomicU64::new(0),
        }
    }

    /// For a log line.
    pub(crate) fn line(&self) -> String {
        format!(
            "host code let go {} times ({} KB), read back {} times ({} KB, {} us), not read back {} times",
            self.dropped.load(Relaxed),
            self.dropped_bytes.load(Relaxed) >> 10,
            self.reread.load(Relaxed),
            self.reread_bytes.load(Relaxed) >> 10,
            self.reread_ns.load(Relaxed) / 1000,
            self.lost.load(Relaxed),
        )
    }
}

/// One translation's host DXIL.
pub(crate) struct Code {
    held: Mutex<Option<Bytes>>,
    hash: [u8; 32],
    /// Its bytes are in the count of kept host code.
    kept: Option<&'static AtomicU64>,
    counts: &'static Counts,
    /// Never let go.
    pinned: bool,
}

impl Code {
    /// Host code counted in `kept` while it is held; `pinned`: for good.
    pub(crate) fn new(bytes: Vec<u8>, pinned: bool, kept: &'static AtomicU64, counts: &'static Counts) -> Self {
        kept.fetch_add(bytes.len() as u64, Relaxed);
        Self { hash: *blake3::hash(&bytes).as_bytes(), held: Mutex::new(Some(Arc::new(bytes))), kept: Some(kept), counts, pinned }
    }

    /// Host code held for good and counted nowhere: an override's.
    pub(crate) fn pinned(bytes: Vec<u8>, counts: &'static Counts) -> Self {
        Self { hash: [0; 32], held: Mutex::new(Some(Arc::new(bytes))), kept: None, counts, pinned: true }
    }

    fn slot(&self) -> MutexGuard<'_, Option<Bytes>> {
        self.held.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The bytes, if they are held now.
    pub(crate) fn held(&self) -> Option<Bytes> {
        self.slot().clone()
    }

    /// The bytes: those held, else what `reread` gives, which is held again from here on.
    /// `reread` is given their hash; bytes with another one are refused (the pipeline's
    /// bindings are those of the bytes let go). Other askers of the same shader wait for it.
    pub(crate) fn bytes(&self, reread: impl FnOnce(&[u8; 32]) -> Result<Vec<u8>, String>) -> Result<Bytes, String> {
        let mut slot = self.slot();
        if let Some(bytes) = &*slot {
            return Ok(bytes.clone());
        }
        let began = std::time::Instant::now();
        let read = reread(&self.hash).and_then(|bytes| {
            if blake3::hash(&bytes).as_bytes() == &self.hash {
                Ok(bytes)
            } else {
                Err("its host code read back is not what was let go".to_owned())
            }
        });
        let bytes = match read {
            Ok(bytes) => Arc::new(bytes),
            Err(e) => {
                self.counts.lost.fetch_add(1, Relaxed);
                return Err(e);
            }
        };
        let len = bytes.len() as u64;
        self.counts.reread.fetch_add(1, Relaxed);
        self.counts.reread_bytes.fetch_add(len, Relaxed);
        self.counts.reread_ns.fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
        if let Some(kept) = self.kept {
            kept.fetch_add(len, Relaxed);
        }
        *slot = Some(bytes.clone());
        Ok(bytes)
    }

    /// Lets the bytes go, unless they are held for good: true if they were. A pipeline still
    /// being made from them holds its own [`Bytes`] until it is made.
    pub(crate) fn let_go(&self) -> bool {
        if self.pinned {
            return false;
        }
        let Some(bytes) = self.slot().take() else { return false };
        let len = bytes.len() as u64;
        if let Some(kept) = self.kept {
            kept.fetch_sub(len, Relaxed);
        }
        self.counts.dropped.fetch_add(1, Relaxed);
        self.counts.dropped_bytes.fetch_add(len, Relaxed);
        true
    }
}

/// `VICTORY_DROP_DXIL`, on unless `=0` since landing5 (allocator commit 2489 to 2564 MiB in runs
/// s26 and s28 to s30 of 20261202 against 2803 to 2809 without, some -240), read once at launch:
/// it changes who owns the translations' memory. `=0`: every translation's host code is kept.
#[cfg(windows)]
pub(crate) fn drops() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_DROP_DXIL").is_none_or(|v| v != "0");
        if on {
            tracing::info!("VICTORY_DROP_DXIL: shaders' host code is let go once a pipeline is made from it (=0: kept)");
        }
        on
    })
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::collections::HashMap;

    use super::*;

    macro_rules! code {
        ($bytes:expr, $pinned:expr) => {{
            static KEPT: AtomicU64 = AtomicU64::new(0);
            static COUNTS: Counts = Counts::new();
            (Code::new($bytes, $pinned, &KEPT, &COUNTS), &KEPT, &COUNTS)
        }};
    }

    /// A translator, and a shader cache keyed by container in front of it.
    #[derive(Default)]
    struct Fake {
        entries: HashMap<Vec<u8>, Vec<u8>>,
        translated: Cell<u32>,
    }

    impl Fake {
        fn translate(&self, container: &[u8]) -> Vec<u8> {
            self.translated.set(self.translated.get() + 1);
            [b"DXBC", container, &[7; 100]].concat()
        }

        fn store(&mut self, container: &[u8]) -> Vec<u8> {
            let bytes = self.translate(container);
            self.entries.insert(container.to_vec(), bytes.clone());
            bytes
        }

        fn read(&self, container: &[u8]) -> Result<Vec<u8>, String> {
            Ok(self.entries.get(container).cloned().unwrap_or_else(|| self.translate(container)))
        }
    }

    #[test]
    fn dropped_code_comes_back_from_the_cache_the_same() {
        let mut cache = Fake::default();
        let first = cache.store(b"shader");
        let (code, kept, counts) = code!(first.clone(), false);
        let len = first.len() as u64;
        assert_eq!(kept.load(Relaxed), len);
        // "A pipeline" made from it holds the bytes, then lets them go.
        let held = code.bytes(|_| panic!("read back while held")).unwrap();
        assert!(code.let_go());
        drop(held);
        assert!(code.held().is_none());
        assert_eq!(kept.load(Relaxed), 0, "the kept bytes go down by what was let go");
        assert!(!code.let_go(), "let go once");
        assert_eq!(kept.load(Relaxed), 0);
        let again = code.bytes(|_| cache.read(b"shader")).unwrap();
        assert_eq!(blake3::hash(&again), blake3::hash(&first));
        assert_eq!(cache.translated.get(), 1, "from the cache, not translated again");
        assert_eq!(kept.load(Relaxed), len, "and back up on the read");
        code.bytes(|_| panic!("held again")).unwrap();
        assert_eq!(counts.dropped.load(Relaxed), 1);
        assert_eq!(counts.dropped_bytes.load(Relaxed), len);
        assert_eq!(counts.reread.load(Relaxed), 1);
        assert_eq!(counts.reread_bytes.load(Relaxed), len);
    }

    #[test]
    fn dropped_code_is_translated_again_where_the_cache_lost_it() {
        let mut cache = Fake::default();
        let first = cache.store(b"shader");
        let (code, kept, _) = code!(first.clone(), false);
        assert!(code.let_go());
        cache.entries.clear();
        assert_eq!(*code.bytes(|_| cache.read(b"shader")).unwrap(), first);
        assert_eq!(cache.translated.get(), 2);
        assert_eq!(kept.load(Relaxed), first.len() as u64);
    }

    #[test]
    fn other_bytes_are_refused_and_the_next_asker_tries_again() {
        let (code, kept, counts) = code!(b"DXBC one".to_vec(), false);
        assert!(code.let_go());
        assert!(code.bytes(|_| Ok(b"DXBC two".to_vec())).is_err());
        assert!(code.bytes(|_| Err("gone".into())).is_err());
        assert!(code.held().is_none());
        assert_eq!(kept.load(Relaxed), 0);
        assert_eq!(counts.lost.load(Relaxed), 2);
        assert_eq!(*code.bytes(|_| Ok(b"DXBC one".to_vec())).unwrap(), b"DXBC one");
    }

    #[test]
    fn a_pipeline_being_made_keeps_its_bytes_across_a_drop() {
        let (code, _, _) = code!(vec![5; 4096], false);
        let held = code.bytes(|_| unreachable!()).unwrap();
        let at = held.as_ptr();
        assert_eq!(Arc::strong_count(&held), 2);
        std::thread::scope(|s| {
            s.spawn(|| assert!(code.let_go()));
        });
        assert_eq!(Arc::strong_count(&held), 1, "only the maker holds them now");
        assert_eq!(held.as_ptr(), at);
        assert!(held.iter().all(|&b| b == 5));
        let again = code.bytes(|_| Ok(vec![5; 4096])).unwrap();
        assert_ne!(again.as_ptr(), held.as_ptr());
    }

    #[test]
    fn linked_and_overridden_code_is_never_dropped() {
        let (linked, kept, counts) = code!(vec![1; 64], true);
        let overridden = Code::pinned(vec![2; 32], counts);
        for code in [&linked, &overridden] {
            assert!(!code.let_go());
            assert!(code.held().is_some());
        }
        assert_eq!(kept.load(Relaxed), 64, "an override is not in the count, a linked shader stays in it");
        assert_eq!(counts.dropped.load(Relaxed), 0);
    }
}
