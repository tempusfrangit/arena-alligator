//! Exhaustive Loom concurrency models for the elastic ring state machine and
//! per-slot entrant guard.

use alloc::vec;

use loom::thread;

use crate::elastic::{
    ElasticPolicy, ElasticRing, ExpandOutcome, ManagedRing, RingController, RingLiveCounter,
    RingState,
};
use crate::sync::Arc;
use crate::sync::atomic::{AtomicUsize, Ordering};
use crate::sync::ring_ref::RingArc;

struct ModelRing {
    capacity: usize,
    live: RingLiveCounter,
    drops: Arc<AtomicUsize>,
}

impl ModelRing {
    fn new(capacity: usize, live: RingLiveCounter, drops: Arc<AtomicUsize>) -> Self {
        Self {
            capacity,
            live,
            drops,
        }
    }
}

impl ElasticRing for ModelRing {
    fn capacity(&self) -> usize {
        self.capacity
    }
}

impl Drop for ModelRing {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::Relaxed);
    }
}

struct Pin {
    ring: RingArc<ManagedRing<ModelRing>>,
    units: usize,
}

impl Drop for Pin {
    fn drop(&mut self) {
        self.ring.ring().live.sub(self.units);
    }
}

fn zero_window_policy() -> ElasticPolicy {
    ElasticPolicy::new()
        .expand_threshold_bps(8_000)
        .quiesce_threshold_bps(7_500)
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0)
}

fn new_ctrl(caps: &[usize]) -> (Arc<RingController<ModelRing>>, Arc<AtomicUsize>) {
    let drops = Arc::new(AtomicUsize::new(0));
    let base_drops = Arc::clone(&drops);
    let base_cap = caps[0];
    let ctrl = Arc::new(RingController::new(
        caps.to_vec().into_boxed_slice(),
        zero_window_policy(),
        |live| ModelRing::new(base_cap, live, base_drops),
    ));
    (ctrl, drops)
}

/// Race: `Quiescing -> Allocating` (`Weak::upgrade()` reopen) vs. last live
/// allocation dropping the draining ring via RAII.
#[test]
fn loom_reopen_vs_last_drop_race() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10]);

        // Open ring 1 and obtain a single pin on ring 1.
        assert_eq!(
            ctrl.try_expand::<()>(true, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(1)
        );
        // Probe until we grab a pin on ring 1.
        let mut pin1 = None;
        for _ in 0..4 {
            let candidate = ctrl.probe_alloc(|m| {
                if m.slot_idx() == 1 {
                    m.ring().live.add(1);
                    Some(Pin {
                        ring: m.clone(),
                        units: 1,
                    })
                } else {
                    None
                }
            });
            if candidate.is_some() {
                pin1 = candidate;
                break;
            }
        }
        let pin1 = pin1.expect("pin on ring 1");

        // Quiesce ring 1 while `pin1` keeps it alive (`total_live = 1 < 75% of 10`).
        assert_eq!(ctrl.maybe_quiesce(), 1);
        assert_eq!(ctrl.slot_state(1), RingState::Quiescing);

        let ctrl_t = Arc::clone(&ctrl);
        let drops_t = Arc::clone(&drops);
        let provision_calls = Arc::new(AtomicUsize::new(0));
        let prov_t = Arc::clone(&provision_calls);

        let t1 = thread::spawn(move || {
            drop(pin1);
        });

        let t2 = thread::spawn(move || {
            ctrl_t.try_expand::<()>(true, |_, live| {
                prov_t.fetch_add(1, Ordering::Relaxed);
                Ok(ModelRing::new(10, live, Arc::clone(&drops_t)))
            })
        });

        t1.join().unwrap();
        let outcome = t2.join().unwrap();

        let m = ctrl.metrics();
        assert_eq!(m.active_rings, 2);
        assert_eq!(m.quiescing_rings, 0);
        assert_eq!(ctrl.slot_state(1), RingState::Allocating);

        match outcome {
            ExpandOutcome::Reopened(1) => {
                assert_eq!(provision_calls.load(Ordering::Relaxed), 0);
                assert_eq!(drops.load(Ordering::Relaxed), 0);
                assert_eq!(m.reopens, 1);
                assert_eq!(m.expansions, 1);
                assert_eq!(m.drops, 0);
            }
            ExpandOutcome::Expanded(1) => {
                assert_eq!(provision_calls.load(Ordering::Relaxed), 1);
                assert_eq!(drops.load(Ordering::Relaxed), 1);
                assert_eq!(m.reopens, 0);
                assert_eq!(m.expansions, 2);
                assert_eq!(m.drops, 1);
            }
            other => panic!("unexpected expand outcome: {other:?}"),
        }
    });
}

/// Race: fast-path `SlotEntrant` (`probe_alloc`) reading `&RingArc` vs.
/// `maybe_quiesce()` downgrading `Allocating -> Quiescing` and dropping the
/// controller's strong `RingArc`.
#[test]
fn loom_entrant_vs_quiesce_downgrade() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10]);

        assert_eq!(
            ctrl.try_expand::<()>(true, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(1)
        );

        let ctrl_probe = Arc::clone(&ctrl);
        let ctrl_quiesce = Arc::clone(&ctrl);

        let t1 = thread::spawn(move || {
            let pin = ctrl_probe.probe_alloc(|m| {
                m.ring().live.add(1);
                Some(Pin {
                    ring: m.clone(),
                    units: 1,
                })
            });
            drop(pin);
        });

        let t2 = thread::spawn(move || ctrl_quiesce.maybe_quiesce());

        t1.join().unwrap();
        let quiesced = t2.join().unwrap();

        assert_eq!(quiesced, 1);
        assert_eq!(ctrl.alloc_top(), 0);
        assert_eq!(ctrl.slot_state(1), RingState::Quiescing);
        assert_eq!(drops.load(Ordering::Relaxed), 1);
        let m = ctrl.metrics();
        assert_eq!(m.active_rings, 1);
        assert_eq!(m.quiescing_rings, 0);
        assert_eq!(m.drops, 1);
    });
}

/// Race: concurrent expansion stampede (`Empty -> Provisioning` single-flight).
#[test]
fn loom_expansion_stampede_single_flight() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10]);
        let provision_calls = Arc::new(AtomicUsize::new(0));

        let c1 = Arc::clone(&ctrl);
        let d1 = Arc::clone(&drops);
        let p1 = Arc::clone(&provision_calls);
        let t1 = thread::spawn(move || {
            c1.try_expand::<()>(true, |_, live| {
                p1.fetch_add(1, Ordering::Relaxed);
                Ok(ModelRing::new(10, live, Arc::clone(&d1)))
            })
        });

        let c2 = Arc::clone(&ctrl);
        let d2 = Arc::clone(&drops);
        let p2 = Arc::clone(&provision_calls);
        let t2 = thread::spawn(move || {
            c2.try_expand::<()>(true, |_, live| {
                p2.fetch_add(1, Ordering::Relaxed);
                Ok(ModelRing::new(10, live, Arc::clone(&d2)))
            })
        });

        let r1 = t1.join().unwrap();
        let r2 = t2.join().unwrap();

        assert_eq!(provision_calls.load(Ordering::Relaxed), 1);
        assert_eq!(ctrl.alloc_top(), 1);
        assert_eq!(ctrl.metrics().expansions, 1);

        let outcomes = vec![r1, r2];
        assert!(outcomes.contains(&ExpandOutcome::Expanded(1)));
        assert!(
            outcomes.contains(&ExpandOutcome::AlreadyProvisioning)
                || outcomes.contains(&ExpandOutcome::AtCapacity)
        );
    });
}

/// Race: provisioning slot 2 while a concurrent `maybe_quiesce()` attempts to
/// quiesce slot 1. Stack Invariant 2 (`0..=alloc_top` contiguous `Allocating`)
/// must hold in every interleaving.
#[test]
fn loom_provisioning_vs_quiesce_preserves_prefix() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10, 10]);

        assert_eq!(
            ctrl.try_expand::<()>(true, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(1)
        );

        let c_exp = Arc::clone(&ctrl);
        let d_exp = Arc::clone(&drops);
        let t_expand = thread::spawn(move || {
            c_exp.try_expand::<()>(true, |_, live| {
                // Yield inside the unlocked provisioning callback so the
                // quiesce thread can race while slot 2 is `Provisioning`.
                thread::yield_now();
                Ok(ModelRing::new(10, live, Arc::clone(&d_exp)))
            })
        });

        let c_qui = Arc::clone(&ctrl);
        let t_quiesce = thread::spawn(move || c_qui.maybe_quiesce());

        let exp_outcome = t_expand.join().unwrap();
        let _ = t_quiesce.join().unwrap();

        // Check stack invariants after both threads complete:
        let top = ctrl.alloc_top();
        for i in 0..=top {
            assert_eq!(ctrl.slot_state(i), RingState::Allocating);
        }
        for i in (top + 1)..ctrl.max_rings() {
            assert_ne!(ctrl.slot_state(i), RingState::Allocating);
            assert_ne!(ctrl.slot_state(i), RingState::Provisioning);
        }
        // Expansion must have opened either slot 1 (fresh or re-opened before
        // the quiescing thread dropped its `RingArc`) or slot 2.
        assert!(matches!(
            exp_outcome,
            ExpandOutcome::Reopened(1) | ExpandOutcome::Expanded(1) | ExpandOutcome::Expanded(2)
        ));
        let m = ctrl.metrics();
        assert_eq!(m.active_rings, top + 1);
        assert_eq!(m.quiescing_rings, 0);
        assert_eq!(m.expansions - m.drops + 1, m.active_rings as u64);
    });
}

/// Race: rings `1` and `2` are both `Quiescing`, ring `2` remains pinned, and
/// ring `1`'s last live reference drops concurrently with a thread re-expanding
/// back through slot `1` and slot `2`.
#[test]
fn loom_out_of_order_drain_and_reexpand() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10, 10]);

        for _ in 0..2 {
            let _ = ctrl.try_expand::<()>(true, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            });
        }

        // Grab one pin on ring 1 and one pin on ring 2.
        let mut pin1 = None;
        let mut pin2 = None;
        for _ in 0..10 {
            let _ = ctrl.probe_alloc(|m| {
                if m.slot_idx() == 1 && pin1.is_none() {
                    m.ring().live.add(1);
                    pin1 = Some(Pin {
                        ring: m.clone(),
                        units: 1,
                    });
                    return Some(());
                }
                if m.slot_idx() == 2 && pin2.is_none() {
                    m.ring().live.add(1);
                    pin2 = Some(Pin {
                        ring: m.clone(),
                        units: 1,
                    });
                    return Some(());
                }
                None
            });
            if pin1.is_some() && pin2.is_some() {
                break;
            }
        }
        let pin1 = pin1.expect("pin on ring 1");
        let pin2 = pin2.expect("pin on ring 2");

        // Cascade-quiesce both ring 2 and ring 1 (`total_live = 2 < 75% of 10`).
        assert_eq!(ctrl.maybe_quiesce(), 2);
        assert_eq!(ctrl.alloc_top(), 0);
        assert_eq!(ctrl.metrics().quiescing_rings, 2);

        let c_exp = Arc::clone(&ctrl);
        let d_exp = Arc::clone(&drops);

        // Thread 1 drains ring 1 (out of order while ring 2 stays pinned).
        let t1 = thread::spawn(move || {
            drop(pin1);
        });

        // Thread 2 re-expands slot 1, then slot 2.
        let t2 = thread::spawn(move || {
            let o1 = c_exp.try_expand::<()>(true, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&d_exp)))
            });
            let o2 = c_exp.try_expand::<()>(true, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&d_exp)))
            });
            (o1, o2)
        });

        t1.join().unwrap();
        let (o1, o2) = t2.join().unwrap();

        // Slot 1 either re-opened or re-provisioned after drain; slot 2 was
        // pinned the entire time and MUST have re-opened in O(1).
        assert!(matches!(
            o1,
            ExpandOutcome::Reopened(1) | ExpandOutcome::Expanded(1)
        ));
        assert_eq!(o2, ExpandOutcome::Reopened(2));
        assert_eq!(ctrl.alloc_top(), 2);
        let m = ctrl.metrics();
        assert_eq!(m.active_rings, 3);
        assert_eq!(m.quiescing_rings, 0);
        assert_eq!(m.expansions - m.drops + 1, 3);

        drop(pin2);
    });
}
