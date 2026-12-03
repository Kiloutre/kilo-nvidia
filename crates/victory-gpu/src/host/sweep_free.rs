//! `VICTORY_SWEEP_FREE_ASIDE` (on by default since landing9, `=0` rolls back; live, read once a
//! sweep, in `live::PROVEN`): what the
//! once-a-second sweep lets go (spare D3D12 buffers, idle host lists and their allocators,
//! pooled CPU buffers) is dropped on a thread of its own instead of on the submitting thread.
//!
//! The sweep already takes each of these out of its pool under the pool's lock and drops it
//! after the lock is let go: nothing names it any more and nothing of it runs on the card (each
//! pool keeps only what its submissions are done with). Its drop is the release of D3D12
//! objects (driver and kernel work that frees the memory) or the free of a large allocation;
//! that work is what this moves. Only where and when it runs changes: everything handed over is
//! dropped, in the order handed over, by one thread. The memory is given back a little later
//! (the thread wakes at once), so the pressure the trims answer is relieved slightly later.
//! `send::let_go` did the same for the send memory's spares (the sweep's trim of them took
//! ~71 ms a second when it was inline).
//!
//! The thread's own time is said on the sweep's line (`sweep_time`).

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::sync::mpsc::Sender;
use std::time::Instant;

/// `VICTORY_SWEEP_FREE_ASIDE`, on unless `0`; live, read once a sweep ([`During::begin`]).
///
/// On by default since landing9: s38 (run `20261203-032139-s38-sweepfree`, live ABBA, 6 rounds,
/// 7 flips each way with no crash, hang, GPU loss or bad picture) took the sweep on the submitting
/// thread from a median of 25.7 ms (max 52.7) to 9.2 ms (max 36.7), the p95 frame lower in 6 of 6
/// rounds (-7.3 ms on average), the median frame flat.
fn on() -> bool {
    crate::toggled!("VICTORY_SWEEP_FREE_ASIDE")
}

thread_local! {
    /// On the thread that sweeps, while it sweeps with the switch on.
    static ASIDE: Cell<bool> = const { Cell::new(false) };
}

/// One sweep: while it lasts, [`let_go`] on this thread hands over (with the switch on).
pub(super) struct During(bool);

impl During {
    pub(super) fn begin() -> Self {
        Self::with(on())
    }

    fn with(aside: bool) -> Self {
        let was = ASIDE.replace(aside);
        Self(was)
    }
}

impl Drop for During {
    fn drop(&mut self) {
        ASIDE.set(self.0);
    }
}

/// Since the last line: batches handed over, batches dropped by the thread, its ns, its
/// longest ns.
static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

type Batch = Box<dyn Send>;

fn thread() -> Option<&'static Sender<Batch>> {
    static FREE: OnceLock<Option<Sender<Batch>>> = OnceLock::new();
    FREE.get_or_init(|| {
        let (send, batches) = std::sync::mpsc::channel::<Batch>();
        std::thread::Builder::new()
            .name("victory-sweep-free".into())
            .spawn(move || {
                for batch in batches {
                    let began = Instant::now();
                    drop(batch);
                    let ns = began.elapsed().as_nanos() as u64;
                    STATS[1].fetch_add(1, Ordering::Relaxed);
                    STATS[2].fetch_add(ns, Ordering::Relaxed);
                    STATS[3].fetch_max(ns, Ordering::Relaxed);
                }
            })
            .ok()
            .map(|_| send)
    })
    .as_ref()
}

/// What a sweep step lets go: dropped here, or, during a sweep with the switch on, on the
/// thread of its own. For what a pool took out under its lock, with nothing naming it.
pub(crate) fn let_go<T: Send + 'static>(going: T) {
    if !ASIDE.get() {
        drop(going);
        return;
    }
    let Some(free) = thread() else {
        drop(going);
        return;
    };
    STATS[0].fetch_add(1, Ordering::Relaxed);
    if let Err(back) = free.send(Box::new(going)) {
        drop(back.0);
    }
}

/// [`let_go`] of a list, nothing handed over if it is empty.
pub(crate) fn let_go_all<T: Send + 'static>(going: Vec<T>) {
    if !going.is_empty() {
        let_go(going);
    }
}

/// For the sweep's line.
pub(super) fn said() -> String {
    let [handed, dropped, ns, longest] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed));
    format!(
        "let go beside the submitting thread (VICTORY_SWEEP_FREE_ASIDE): {handed} batches handed over, {dropped} dropped \
         {:.2} ms (longest {:.2} ms)",
        ns as f64 / 1e6,
        longest as f64 / 1e6
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    /// Notes the thread it is dropped on.
    struct Noted(Arc<Mutex<Vec<std::thread::ThreadId>>>);

    impl Drop for Noted {
        fn drop(&mut self) {
            self.0.lock().unwrap().push(std::thread::current().id());
        }
    }

    fn wait_for(noted: &Arc<Mutex<Vec<std::thread::ThreadId>>>, n: usize) {
        let began = Instant::now();
        while noted.lock().unwrap().len() < n {
            assert!(began.elapsed().as_secs() < 10, "not dropped");
            std::thread::yield_now();
        }
    }

    #[test]
    fn outside_a_sweep_or_with_the_switch_off_it_is_dropped_here() {
        let noted = Arc::new(Mutex::new(Vec::new()));
        let_go(Noted(noted.clone()));
        {
            let _off = During::with(false);
            let_go(Noted(noted.clone()));
        }
        assert_eq!(*noted.lock().unwrap(), vec![std::thread::current().id(); 2]);
    }

    #[test]
    fn during_a_sweep_with_the_switch_on_all_is_dropped_on_the_thread_in_order() {
        let noted = Arc::new(Mutex::new(Vec::new()));
        let order = Arc::new(Mutex::new(Vec::new()));
        {
            let _on = During::with(true);
            for i in 0..50u32 {
                let order = order.clone();
                // (Each batch notes its place as it is dropped.)
                struct Placed(u32, Arc<Mutex<Vec<u32>>>);
                impl Drop for Placed {
                    fn drop(&mut self) {
                        self.1.lock().unwrap().push(self.0);
                    }
                }
                let_go_all(vec![Placed(i, order)]);
                let_go(Noted(noted.clone()));
            }
            // Nothing handed over for an empty list.
            let_go_all(Vec::<Noted>::new());
        }
        // The sweep over: dropped here again.
        let_go(Noted(noted.clone()));
        wait_for(&noted, 51);
        let here = std::thread::current().id();
        let ids = noted.lock().unwrap().clone();
        assert_eq!(ids.iter().filter(|&&id| id == here).count(), 1, "only the one after the sweep here");
        let free = ids.iter().find(|&&id| id != here).copied().expect("dropped on the thread");
        assert!(ids.iter().all(|&id| id == here || id == free), "one thread");
        let began = Instant::now();
        while order.lock().unwrap().len() < 50 {
            assert!(began.elapsed().as_secs() < 10);
            std::thread::yield_now();
        }
        assert_eq!(*order.lock().unwrap(), (0..50).collect::<Vec<_>>(), "in the order handed over");
        assert!(said().contains("batches handed over"));
    }

    #[test]
    fn the_flag_is_put_back_after_a_sweep() {
        assert!(!ASIDE.get());
        {
            let _on = During::with(true);
            assert!(ASIDE.get());
            {
                let _off = During::with(false);
                assert!(!ASIDE.get());
            }
            assert!(ASIDE.get());
        }
        assert!(!ASIDE.get());
    }
}
