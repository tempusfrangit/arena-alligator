//! Exhaustive Loom concurrency models for the elastic ring state machine and
//! per-slot entrant guard.

use alloc::vec;

use loom::thread;

use crate::elastic::{
    ElasticPolicy, ElasticRing, ExpandOutcome, ExpandReason, ManagedRing, RingController,
    RingLiveCounter, RingState,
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
/// allocation dropping the draining ring via RAII (including `slot_live`
/// visibility after `Weak::upgrade() -> None` + `fence(Acquire)`).
#[test]
fn loom_reopen_vs_last_drop_race() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10]);

        assert_eq!(
            ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(1)
        );

        let pin1 = ctrl
            .probe_alloc(|m| {
                if m.slot_idx() == 1 {
                    m.ring().live.add(1);
                    Some(Pin {
                        ring: m.clone(),
                        units: 1,
                    })
                } else {
                    None
                }
            })
            .expect("pin on ring 1");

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
            ctrl_t.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                prov_t.fetch_add(1, Ordering::Relaxed);
                // Slot reuse is gated on `slot_teardown_done`, so the prior
                // generation's `ModelRing::drop` (`drops == 1`) and `live == 0`
                // MUST both be visible before provisioning a replacement ring.
                assert_eq!(drops_t.load(Ordering::Relaxed), 1);
                assert_eq!(live.load(), 0);
                Ok(ModelRing::new(10, live, Arc::clone(&drops_t)))
            })
        });

        t1.join().unwrap();
        let outcome = t2.join().unwrap();

        match outcome {
            ExpandOutcome::Reopened(1) => {
                let m = ctrl.metrics();
                assert_eq!(m.active_rings, 2);
                assert_eq!(m.quiescing_rings, 0);
                assert_eq!(ctrl.slot_state(1), RingState::Allocating);
                assert_eq!(provision_calls.load(Ordering::Relaxed), 0);
                assert_eq!(drops.load(Ordering::Relaxed), 0);
                assert_eq!(m.reopens, 1);
                assert_eq!(m.expansions, 1);
                assert_eq!(m.drops, 0);
            }
            ExpandOutcome::Expanded(1) => {
                let m = ctrl.metrics();
                assert_eq!(m.active_rings, 2);
                assert_eq!(m.quiescing_rings, 0);
                assert_eq!(ctrl.slot_state(1), RingState::Allocating);
                assert_eq!(provision_calls.load(Ordering::Relaxed), 1);
                assert_eq!(drops.load(Ordering::Relaxed), 1);
                assert_eq!(m.reopens, 0);
                assert_eq!(m.expansions, 2);
                assert_eq!(m.drops, 1);
            }
            ExpandOutcome::Draining => {
                assert_eq!(provision_calls.load(Ordering::Relaxed), 0);
                assert_eq!(drops.load(Ordering::Relaxed), 1);
                // Once `t1` has completed `ModelRing::drop` + `RingDropHook`,
                // retrying expansion provisions slot 1 cleanly.
                let retry =
                    ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                        assert_eq!(drops.load(Ordering::Relaxed), 1);
                        assert_eq!(live.load(), 0);
                        Ok(ModelRing::new(10, live, Arc::clone(&drops)))
                    });
                assert_eq!(retry, ExpandOutcome::Expanded(1));
                let m = ctrl.metrics();
                assert_eq!(m.active_rings, 2);
                assert_eq!(m.quiescing_rings, 0);
                assert_eq!(m.expansions, 2);
                assert_eq!(m.drops, 1);
            }
            other => panic!("unexpected expand outcome: {other:?}"),
        }
    });
}

/// Race: fast-path `SlotEntrant` entering **slot 1** (`probe_alloc` skipping
/// slot 0) vs. `maybe_quiesce()` downgrading slot 1 `Allocating -> Quiescing`
/// and dropping the controller's strong `RingArc`.
#[test]
fn loom_entrant_vs_quiesce_downgrade() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10]);

        assert_eq!(
            ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(1)
        );

        let ctrl_probe = Arc::clone(&ctrl);
        let ctrl_quiesce = Arc::clone(&ctrl);

        let t1 = thread::spawn(move || {
            // Return `None` for slot 0 so `t1` ALWAYS enters slot 1 when
            // `alloc_top == 1`, directly racing `SlotEntrant` against
            // `slots[1].quiesce()`.
            let pin = ctrl_probe
                .probe_alloc(|m| {
                    if m.slot_idx() == 1 {
                        m.ring().live.add(1);
                        Some(Pin {
                            ring: m.clone(),
                            units: 1,
                        })
                    } else {
                        None
                    }
                })
                .ok();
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

/// Race: concurrent N-thread expansion stampede (`FullAt { observed_top: 0 }`)
/// with `max_rings == 3`. Verifies single-flight provisioning AND that the
/// losing thread gets `AlreadyProvisioning` or `AlreadyExpanded` without
/// over-expanding into slot 2.
#[test]
fn loom_expansion_stampede_single_flight() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10, 10]);
        let provision_calls = Arc::new(AtomicUsize::new(0));

        let c1 = Arc::clone(&ctrl);
        let d1 = Arc::clone(&drops);
        let p1 = Arc::clone(&provision_calls);
        let t1 = thread::spawn(move || {
            c1.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                p1.fetch_add(1, Ordering::Relaxed);
                Ok(ModelRing::new(10, live, Arc::clone(&d1)))
            })
        });

        let c2 = Arc::clone(&ctrl);
        let d2 = Arc::clone(&drops);
        let p2 = Arc::clone(&provision_calls);
        let t2 = thread::spawn(move || {
            c2.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                p2.fetch_add(1, Ordering::Relaxed);
                Ok(ModelRing::new(10, live, Arc::clone(&d2)))
            })
        });

        let r1 = t1.join().unwrap();
        let r2 = t2.join().unwrap();

        assert_eq!(provision_calls.load(Ordering::Relaxed), 1);
        assert_eq!(ctrl.alloc_top(), 1);
        assert_eq!(ctrl.slot_state(2), RingState::Empty);
        assert_eq!(ctrl.metrics().expansions, 1);

        let outcomes = vec![r1, r2];
        assert!(outcomes.contains(&ExpandOutcome::Expanded(1)));
        assert!(
            outcomes.contains(&ExpandOutcome::AlreadyProvisioning)
                || outcomes.contains(&ExpandOutcome::AlreadyExpanded)
        );
    });
}

/// Race: `finish_provisioning` publishing slot 1 vs. concurrent `probe_alloc`
/// reading `alloc_top` and entering slot 1. Verifies Release-Acquire visibility
/// of `SlotStorage::Allocating` under Loom's `UnsafeCell`.
#[test]
fn loom_finish_provisioning_vs_probe_alloc() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10]);

        let c1 = Arc::clone(&ctrl);
        let d1 = Arc::clone(&drops);
        let t1 = thread::spawn(move || {
            c1.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&d1)))
            })
        });

        let c2 = Arc::clone(&ctrl);
        let t2 = thread::spawn(move || {
            let pin = c2
                .probe_alloc(|m| {
                    if m.slot_idx() == 1 {
                        m.ring().live.add(1);
                        Some(Pin {
                            ring: m.clone(),
                            units: 1,
                        })
                    } else {
                        None
                    }
                })
                .ok();
            drop(pin);
        });

        assert_eq!(t1.join().unwrap(), ExpandOutcome::Expanded(1));
        t2.join().unwrap();
        assert_eq!(ctrl.alloc_top(), 1);
        assert_eq!(ctrl.total_live(), 0);
    });
}

/// Race: provisioning failure (`abort_provisioning`) racing a second thread's
/// `try_expand`. Slot must never wedge in `Provisioning`.
#[test]
fn loom_provision_failure_vs_concurrent_expand() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10]);

        let c1 = Arc::clone(&ctrl);
        let t1 = thread::spawn(move || {
            c1.try_expand(ExpandReason::FullAt { observed_top: 0 }, |_, _| Err("oom"))
        });

        let c2 = Arc::clone(&ctrl);
        let d2 = Arc::clone(&drops);
        let t2 = thread::spawn(move || {
            c2.try_expand::<&'static str>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&d2)))
            })
        });

        let r1 = t1.join().unwrap();
        let r2 = t2.join().unwrap();

        match (r1, r2) {
            (ExpandOutcome::ProvisionFailed("oom"), ExpandOutcome::AlreadyProvisioning) => {
                assert_eq!(ctrl.alloc_top(), 0);
                assert_eq!(ctrl.slot_state(1), RingState::Empty);
            }
            (ExpandOutcome::ProvisionFailed("oom"), ExpandOutcome::Expanded(1))
            | (ExpandOutcome::AlreadyProvisioning, ExpandOutcome::Expanded(1))
            | (ExpandOutcome::AlreadyExpanded, ExpandOutcome::Expanded(1)) => {
                assert_eq!(ctrl.alloc_top(), 1);
                assert_eq!(ctrl.slot_state(1), RingState::Allocating);
            }
            other => panic!("unexpected outcome pair: {other:?}"),
        }
    });
}

/// Race: provisioning slot 2 while a concurrent `maybe_quiesce()` attempts to
/// quiesce slot 1. Stack Invariant 2 (`0..=alloc_top` contiguous `Allocating`)
/// must hold in every interleaving, and `maybe_quiesce()` is strictly bounded.
#[test]
fn loom_provisioning_vs_quiesce_preserves_prefix() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10, 10]);

        assert_eq!(
            ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(1)
        );

        let c_exp = Arc::clone(&ctrl);
        let d_exp = Arc::clone(&drops);
        let t_expand = thread::spawn(move || {
            c_exp.try_expand::<()>(ExpandReason::FullAt { observed_top: 1 }, |_, live| {
                thread::yield_now();
                Ok(ModelRing::new(10, live, Arc::clone(&d_exp)))
            })
        });

        let c_qui = Arc::clone(&ctrl);
        let t_quiesce = thread::spawn(move || c_qui.maybe_quiesce());

        let exp_outcome = t_expand.join().unwrap();
        let quiesced = t_quiesce.join().unwrap();
        assert!(quiesced <= 2);

        let top = ctrl.alloc_top();
        for i in 0..=top {
            assert_eq!(ctrl.slot_state(i), RingState::Allocating);
        }
        for i in (top + 1)..ctrl.max_rings() {
            assert_ne!(ctrl.slot_state(i), RingState::Allocating);
            assert_ne!(ctrl.slot_state(i), RingState::Provisioning);
        }
        assert!(matches!(
            exp_outcome,
            ExpandOutcome::AlreadyExpanded
                | ExpandOutcome::Reopened(1)
                | ExpandOutcome::Expanded(1)
                | ExpandOutcome::Expanded(2)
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

        for top in 0..2 {
            let _ = ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: top }, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            });
        }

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

        assert_eq!(ctrl.maybe_quiesce(), 2);
        assert_eq!(ctrl.alloc_top(), 0);
        assert_eq!(ctrl.metrics().quiescing_rings, 2);

        let c_exp = Arc::clone(&ctrl);
        let d_exp = Arc::clone(&drops);

        let t1 = thread::spawn(move || {
            drop(pin1);
        });

        let t2 = thread::spawn(move || {
            let o1 = c_exp.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                assert_eq!(
                    d_exp.load(Ordering::Relaxed),
                    1,
                    "slot 1 reused before prior ring 1 destructor finished"
                );
                Ok(ModelRing::new(10, live, Arc::clone(&d_exp)))
            });
            let o2 = if matches!(o1, ExpandOutcome::Reopened(1) | ExpandOutcome::Expanded(1)) {
                Some(
                    c_exp.try_expand::<()>(ExpandReason::FullAt { observed_top: 1 }, |_, live| {
                        Ok(ModelRing::new(10, live, Arc::clone(&d_exp)))
                    }),
                )
            } else {
                None
            };
            (o1, o2)
        });

        t1.join().unwrap();
        let (o1, o2) = t2.join().unwrap();

        match o1 {
            ExpandOutcome::Reopened(1) | ExpandOutcome::Expanded(1) => {
                assert_eq!(o2, Some(ExpandOutcome::Reopened(2)));
            }
            ExpandOutcome::Draining => {
                assert_eq!(o2, None);
                let retry1 =
                    ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                        assert_eq!(drops.load(Ordering::Relaxed), 1);
                        Ok(ModelRing::new(10, live, Arc::clone(&drops)))
                    });
                assert_eq!(retry1, ExpandOutcome::Expanded(1));
                let retry2 = ctrl
                    .try_expand::<()>(ExpandReason::FullAt { observed_top: 1 }, |_, live| {
                        Ok(ModelRing::new(10, live, Arc::clone(&drops)))
                    });
                assert_eq!(retry2, ExpandOutcome::Reopened(2));
            }
            other => panic!("unexpected o1 outcome: {other:?}"),
        }
        assert_eq!(ctrl.alloc_top(), 2);
        let m = ctrl.metrics();
        assert_eq!(m.active_rings, 3);
        assert_eq!(m.quiescing_rings, 0);
        assert_eq!(m.live_capacity, 30);
        assert_eq!(m.expansions - m.drops + 1, 3);

        drop(pin2);
    });
}

/// Race: `RingController::metrics()` reading `live_capacity` concurrently with
/// a `Quiescing -> Allocating` reopen of ring 1.
#[test]
fn loom_metrics_live_capacity_never_dips_across_reopen() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10]);

        assert_eq!(
            ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(1)
        );
        let pin1 = ctrl
            .probe_alloc(|managed| {
                if managed.slot_idx() == 1 {
                    managed.ring().live.add(1);
                    Some(Pin {
                        ring: managed.clone(),
                        units: 1,
                    })
                } else {
                    None
                }
            })
            .expect("pinned ring 1");
        assert_eq!(ctrl.maybe_quiesce(), 1);
        assert_eq!(ctrl.metrics().live_capacity, 20);

        let c1 = Arc::clone(&ctrl);
        let d1 = Arc::clone(&drops);
        let t1 = thread::spawn(move || {
            let outcome = c1
                .try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                    Ok(ModelRing::new(10, live, Arc::clone(&d1)))
                });
            assert_eq!(outcome, ExpandOutcome::Reopened(1));
        });

        let c2 = Arc::clone(&ctrl);
        let t2 = thread::spawn(move || {
            let m = c2.metrics();
            assert_eq!(
                m.live_capacity, 20,
                "live_capacity under-reported during reopen: {m:?}"
            );
        });

        t1.join().unwrap();
        t2.join().unwrap();

        assert_eq!(ctrl.maybe_quiesce(), 1);
        drop(pin1);
        let final_m = ctrl.metrics();
        assert_eq!(final_m.live_capacity, 10);
        assert_eq!(final_m.drops, 1);
    });
}

/// Race: `total_live()` reading bounded live units concurrently with
/// `maybe_quiesce()` moving ring 1 from `Allocating` to `Quiescing`. Ring 1's
/// live allocation must remain visible in `total_live()` on every interleaving.
#[test]
fn loom_total_live_counts_draining_ring_during_quiesce() {
    loom::model(|| {
        let (ctrl, drops) = new_ctrl(&[10, 10, 10, 10]);

        assert_eq!(
            ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
                Ok(ModelRing::new(10, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(1)
        );
        let pin1 = ctrl
            .probe_alloc(|managed| {
                if managed.slot_idx() == 1 {
                    managed.ring().live.add(3);
                    Some(Pin {
                        ring: managed.clone(),
                        units: 3,
                    })
                } else {
                    None
                }
            })
            .expect("pinned ring 1");

        let c1 = Arc::clone(&ctrl);
        let t1 = thread::spawn(move || {
            assert_eq!(c1.maybe_quiesce(), 1);
        });

        let c2 = Arc::clone(&ctrl);
        let t2 = thread::spawn(move || {
            assert_eq!(
                c2.total_live(),
                3,
                "total_live missed live units on ring transitioning to Quiescing"
            );
        });

        t1.join().unwrap();
        t2.join().unwrap();
        drop(pin1);
        assert_eq!(ctrl.total_live(), 0);
    });
}
