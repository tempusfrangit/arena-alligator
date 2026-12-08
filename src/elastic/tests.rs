use alloc::vec;
use alloc::vec::Vec;

use crate::elastic::{
    ElasticPolicy, ElasticRing, ExpandOutcome, ExpandReason, ManagedRing, PlacementPolicy,
    RingController, RingLiveCounter, RingState,
};
use crate::sync::Arc;
use crate::sync::atomic::{AtomicUsize, Ordering};
use crate::sync::ring_ref::RingArc;

/// Lightweight test ring tracking live units and Drop execution.
struct FakeRing {
    capacity: usize,
    live: RingLiveCounter,
    dropped_counter: Arc<AtomicUsize>,
    on_drop_check: Option<alloc::boxed::Box<dyn FnOnce() + Send + Sync>>,
}

impl FakeRing {
    fn new(capacity: usize, live: RingLiveCounter, dropped_counter: Arc<AtomicUsize>) -> Self {
        Self {
            capacity,
            live,
            dropped_counter,
            on_drop_check: None,
        }
    }

    fn with_drop_check(
        capacity: usize,
        live: RingLiveCounter,
        dropped_counter: Arc<AtomicUsize>,
        check: impl FnOnce() + Send + Sync + 'static,
    ) -> Self {
        Self {
            capacity,
            live,
            dropped_counter,
            on_drop_check: Some(alloc::boxed::Box::new(check)),
        }
    }

    fn try_claim(&self, units: usize) -> bool {
        let mut cur = self.live.load();
        loop {
            if cur.saturating_add(units) > self.capacity {
                return false;
            }
            self.live.add(units);
            if self.live.load() <= self.capacity {
                return true;
            }
            self.live.sub(units);
            let next = self.live.load();
            if next == cur {
                return false;
            }
            cur = next;
        }
    }
}

impl ElasticRing for FakeRing {
    fn capacity(&self) -> usize {
        self.capacity
    }
}

impl Drop for FakeRing {
    fn drop(&mut self) {
        if let Some(check) = self.on_drop_check.take() {
            check();
        }
        self.dropped_counter.fetch_add(1, Ordering::Relaxed);
    }
}

/// Simulates a live `Buffer` / `RawRegion` / frozen `Bytes` holding a strong
/// reference to its owning `ManagedRing<FakeRing>`.
struct FakeAlloc {
    ring: RingArc<ManagedRing<FakeRing>>,
    units: usize,
}

impl FakeAlloc {
    fn slot_idx(&self) -> usize {
        self.ring.slot_idx()
    }
}

impl Drop for FakeAlloc {
    fn drop(&mut self) {
        // Mirror `ArenaRef::release`: decrement live units BEFORE `self.ring`
        // (`RingArc`) drops.
        self.ring.ring().live.sub(self.units);
    }
}

/// Returns `Ok((alloc, in_backoff))` on hit, or `Err(observed_top)` on miss.
fn alloc_from(
    controller: &RingController<FakeRing>,
    units: usize,
) -> Result<(FakeAlloc, bool), usize> {
    let in_backoff = controller.note_alloc_attempt();
    controller
        .probe_alloc(|managed| {
            if managed.ring().try_claim(units) {
                Some(FakeAlloc {
                    ring: managed.clone(),
                    units,
                })
            } else {
                None
            }
        })
        .map(|a| (a, in_backoff))
}

fn make_controller(
    capacities: &[usize],
    policy: ElasticPolicy,
) -> (RingController<FakeRing>, Arc<AtomicUsize>) {
    let drops = Arc::new(AtomicUsize::new(0));
    let drops_base = Arc::clone(&drops);
    let base_cap = capacities[0];
    let controller = RingController::new(capacities.to_vec().into_boxed_slice(), policy, |live| {
        FakeRing::new(base_cap, live, drops_base)
    });
    (controller, drops)
}

#[test]
fn single_ring_max_rings_one_never_expands_or_quiesces() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100], policy);

    let (a, in_backoff) = alloc_from(&ctrl, 100).unwrap();
    assert!(!in_backoff);
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, _| {
            unreachable!()
        }),
        ExpandOutcome::AtCapacity
    );
    assert!(matches!(alloc_from(&ctrl, 1), Err(0)));
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, _| {
            unreachable!()
        }),
        ExpandOutcome::AtCapacity
    );
    drop(a);
    assert_eq!(ctrl.maybe_quiesce(), 0);
    assert_eq!(ctrl.metrics().active_rings, 1);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
}

#[test]
fn base_ring_is_permanent_and_never_quiesces() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(ctrl.slot_state(0), RingState::Allocating);
    assert_eq!(ctrl.slot_state(1), RingState::Empty);
    assert_eq!(ctrl.maybe_quiesce(), 0);

    let m = ctrl.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.active_capacity, 100);
    assert_eq!(m.draining_capacity, 0);
    assert_eq!(m.live_capacity, 100);
    assert_eq!(drops.load(Ordering::Relaxed), 0);
}

#[test]
fn quiesce_threshold_zero_disables_automatic_quiescing() {
    let policy = ElasticPolicy::new()
        .quiesce_threshold_bps(0)
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    // Even with 0 live units, quiesce_threshold_bps == 0 keeps ring 1 open.
    assert_eq!(ctrl.maybe_quiesce(), 0);
    assert_eq!(ctrl.alloc_top(), 1);
    assert_eq!(ctrl.slot_state(1), RingState::Allocating);
}

#[test]
fn expand_at_threshold_and_respect_hysteresis_band() {
    let policy = ElasticPolicy::new()
        .expand_threshold_bps(8_000)
        .quiesce_threshold_bps(7_500)
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    // 79% -> below 80% threshold
    let (a, in_backoff) = alloc_from(&ctrl, 79).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, _| {
            unreachable!()
        }),
        ExpandOutcome::NotNeeded
    );

    // +1 -> 80% -> expands ring 1
    let (b, in_backoff) = alloc_from(&ctrl, 1).unwrap();
    let res = ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, live| {
        Ok(FakeRing::new(100, live, Arc::clone(&drops)))
    });
    assert_eq!(res, ExpandOutcome::Expanded(1));
    assert_eq!(ctrl.alloc_top(), 1);
    assert_eq!(ctrl.slot_state(1), RingState::Allocating);

    // 75% is within hysteresis band (not strictly below 75%)
    drop(b);
    drop(a);
    let (c, _) = alloc_from(&ctrl, 75).unwrap();
    assert_eq!(ctrl.maybe_quiesce(), 0);
    assert_eq!(ctrl.alloc_top(), 1);

    // 74% -> strictly below 75% -> quiesces ring 1
    drop(c);
    let (d, _) = alloc_from(&ctrl, 74).unwrap();
    assert_eq!(ctrl.maybe_quiesce(), 1);
    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(ctrl.slot_state(1), RingState::Quiescing);

    drop(d);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    assert_eq!(ctrl.metrics().drops, 1);
    assert_eq!(ctrl.metrics().quiescing_rings, 0);
}

#[test]
fn hold_window_backoff_and_burst_override_prevent_thrash() {
    let policy = ElasticPolicy::new()
        .expand_threshold_bps(8_000)
        .quiesce_threshold_bps(8_000) // 0% hysteresis: protected by hold + backoff
        .burst_override_bps(9_000)
        .expand_backoff_ops(3)
        .min_ring_hold_ops(2);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    let (a, in_backoff) = alloc_from(&ctrl, 80).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );

    // Free everything, leaving 0 live. First 2 `maybe_quiesce` calls are held.
    drop(a);
    assert_eq!(ctrl.maybe_quiesce(), 0);
    assert_eq!(ctrl.maybe_quiesce(), 0);
    assert_eq!(ctrl.alloc_top(), 1);

    // 3rd call quiesces and immediately drops empty ring 1, arming backoff = 3.
    assert_eq!(ctrl.maybe_quiesce(), 1);
    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(drops.load(Ordering::Relaxed), 1);

    // Back to 85%: suppressed by post-drop backoff (alloc attempt #1 of 3).
    let (b, in_backoff) = alloc_from(&ctrl, 85).unwrap();
    assert!(in_backoff);
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, _| {
            unreachable!()
        }),
        ExpandOutcome::NotNeeded
    );

    // Push to 90%: burst override bypasses backoff immediately (attempt #2 of 3).
    let (c, in_backoff) = alloc_from(&ctrl, 5).unwrap();
    assert!(in_backoff);
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(ctrl.metrics().expansions, 2);

    drop(c);
    drop(b);
}

#[test]
fn backoff_suppresses_exact_configured_count_including_one() {
    let policy = ElasticPolicy::new()
        .expand_threshold_bps(8_000)
        .quiesce_threshold_bps(7_500)
        .burst_override_bps(9_500)
        .expand_backoff_ops(1)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    let (a, in_backoff) = alloc_from(&ctrl, 80).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    drop(a);
    assert_eq!(ctrl.maybe_quiesce(), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 1);

    // Attempt 1 of 1: suppressed!
    let (h1, in_backoff) = alloc_from(&ctrl, 80).unwrap();
    assert!(in_backoff);
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, _| {
            unreachable!()
        }),
        ExpandOutcome::NotNeeded
    );

    // Attempt 2: backoff expired -> expands!
    let (h2, in_backoff) = alloc_from(&ctrl, 1).unwrap();
    assert!(!in_backoff);
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );

    drop(h2);
    drop(h1);
}

#[test]
fn full_at_bypasses_thresholds_and_rejects_stale_observed_top() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(100)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100, 100], policy);

    // Only 10% live, yet forced expansion at observed_top = 0 opens ring 1.
    let (_a, _) = alloc_from(&ctrl, 10).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(ctrl.alloc_top(), 1);

    // A second thread arriving with stale observed_top = 0 must NOT over-expand
    // into slot 2; it gets AlreadyExpanded so it retries probing slot 1.
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, _| {
            panic!("stale FullAt must not provision slot 2");
        }),
        ExpandOutcome::AlreadyExpanded
    );
    assert_eq!(ctrl.alloc_top(), 1);
}

#[test]
fn ring_drop_runs_before_drops_metric_increments() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);
    let ctrl = Arc::new(ctrl);
    let ctrl_check = Arc::clone(&ctrl);

    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
            Ok(FakeRing::with_drop_check(
                100,
                live,
                Arc::clone(&drops),
                move || {
                    // While `R::drop` (`Dealloc`) is executing, `RingDropHook`
                    // must NOT have run yet!
                    let m = ctrl_check.metrics();
                    assert_eq!(m.drops, 0);
                    assert_eq!(m.quiescing_rings, 1);
                    assert_eq!(m.draining_capacity, 100);
                },
            ))
        }),
        ExpandOutcome::Expanded(1)
    );

    assert_eq!(ctrl.maybe_quiesce(), 1);
    let m = ctrl.metrics();
    assert_eq!(m.drops, 1);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.draining_capacity, 0);
}

#[test]
fn reopen_quiescing_ring_avoids_provisioning() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    let (a, in_backoff) = alloc_from(&ctrl, 80).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );

    // Force a pin onto ring 1 by filling ring 0 completely first.
    let (fill0, _) = alloc_from(&ctrl, 20).unwrap();
    let (pin1, _) = alloc_from(&ctrl, 10).unwrap();
    assert_eq!(pin1.slot_idx(), 1);

    // Drop ring 0's allocations so total_live = 10 < 75 -> ring 1 quiesces while pinned.
    drop(a);
    drop(fill0);
    assert_eq!(ctrl.maybe_quiesce(), 1);
    assert_eq!(ctrl.slot_state(1), RingState::Quiescing);
    assert_eq!(ctrl.metrics().quiescing_rings, 1);
    assert_eq!(ctrl.metrics().draining_capacity, 100);
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    // Push live to 80 (10 on quiescing ring 1 + 70 on ring 0) -> re-opens ring 1 in O(1)!
    let (burst, in_backoff) = alloc_from(&ctrl, 70).unwrap();
    let outcome = ctrl.try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, _| {
        panic!("reopen must not invoke provisioning callback");
    });
    assert_eq!(outcome, ExpandOutcome::Reopened(1));
    assert_eq!(ctrl.alloc_top(), 1);
    assert_eq!(ctrl.slot_state(1), RingState::Allocating);

    let m = ctrl.metrics();
    assert_eq!(m.reopens, 1);
    assert_eq!(m.expansions, 1);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.draining_capacity, 0);
    assert_eq!(m.drops, 0);

    drop(burst);
    drop(pin1);
}

#[test]
fn out_of_order_drain_preserves_stack_invariants() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100, 100], policy);

    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 1 }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(2)
    );

    let mut held = Vec::new();
    let mut pin2 = None;
    for _ in 0..3 {
        let (h, _) = alloc_from(&ctrl, 100).unwrap();
        if h.slot_idx() == 2 {
            pin2 = Some(h);
        } else {
            held.push(h);
        }
    }
    let mut pin2 = pin2.expect("must have allocated on ring 2");
    drop(held);
    pin2.ring.ring().live.sub(90);
    pin2.units = 10;

    // Now total_live = 10: both ring 2 and ring 1 cascade-quiesce!
    assert_eq!(ctrl.maybe_quiesce(), 2);
    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(ctrl.slot_state(1), RingState::Quiescing);
    assert_eq!(ctrl.slot_state(2), RingState::Quiescing);

    // Ring 1 had 0 live and drained IN PLACE immediately, while ring 2 stays pinned!
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    let m = ctrl.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 1);
    assert_eq!(m.draining_capacity, 100);
    assert_eq!(m.drops, 1);

    // Re-expand step 1: must provision fresh ring 1 (old ring 1 already dropped).
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |idx, live| {
            assert_eq!(idx, 1);
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(ctrl.alloc_top(), 1);
    assert_eq!(ctrl.slot_state(1), RingState::Allocating);
    assert_eq!(ctrl.slot_state(2), RingState::Quiescing);

    // Re-expand step 2: must re-open pinned ring 2 in O(1) without provisioning!
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 1 }, |_, _| {
            panic!("ring 2 is still alive and must reopen");
        }),
        ExpandOutcome::Reopened(2)
    );
    assert_eq!(ctrl.alloc_top(), 2);
    assert_eq!(ctrl.slot_state(2), RingState::Allocating);
    assert_eq!(ctrl.metrics().quiescing_rings, 0);
    assert_eq!(ctrl.metrics().reopens, 1);

    drop(pin2);
}

#[test]
fn cascading_quiesce_collapses_multiple_rings() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100, 100, 100], policy);

    for expected in 1..=3 {
        assert_eq!(
            ctrl.try_expand::<()>(
                ExpandReason::FullAt {
                    observed_top: expected - 1,
                },
                |idx, live| {
                    assert_eq!(idx, expected);
                    Ok(FakeRing::new(100, live, Arc::clone(&drops)))
                }
            ),
            ExpandOutcome::Expanded(expected)
        );
    }
    assert_eq!(ctrl.alloc_top(), 3);
    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 3 }, |_, _| {
            unreachable!()
        }),
        ExpandOutcome::AtCapacity
    );

    assert_eq!(ctrl.maybe_quiesce(), 3);
    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(drops.load(Ordering::Relaxed), 3);

    let m = ctrl.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.quiesces, 3);
    assert_eq!(m.drops, 3);
}

#[test]
fn provisioning_error_reverts_slot_and_allows_retry() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    assert_eq!(
        ctrl.try_expand(ExpandReason::FullAt { observed_top: 0 }, |_, _| Err("oom")),
        ExpandOutcome::ProvisionFailed("oom")
    );
    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(ctrl.slot_state(1), RingState::Empty);
    assert_eq!(ctrl.metrics().expansions, 0);

    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(ctrl.alloc_top(), 1);
}

#[cfg(feature = "std")]
#[test]
fn provisioning_panic_reverts_slot_via_drop_guard() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, _| {
            panic!("callback boom")
        });
    }));
    assert!(panicked.is_err());
    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(ctrl.slot_state(1), RingState::Empty);

    assert_eq!(
        ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: 0 }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(ctrl.alloc_top(), 1);
}

#[test]
fn round_robin_spreads_across_active_rings() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100, 100], policy);

    for top in 0..2 {
        let _ = ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: top }, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        });
    }

    let mut hits = vec![0usize; 3];
    let mut allocs = Vec::new();
    for _ in 0..30 {
        let (h, _) = alloc_from(&ctrl, 1).unwrap();
        hits[h.slot_idx()] += 1;
        allocs.push(h);
    }
    assert_eq!(hits, vec![10, 10, 10]);
    drop(allocs);
}

#[test]
fn first_fit_packs_lower_rings_before_spilling_upward() {
    let policy = ElasticPolicy::new()
        .placement(PlacementPolicy::FirstFit)
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[10, 10, 10], policy);

    for top in 0..2 {
        let _ = ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: top }, |_, live| {
            Ok(FakeRing::new(10, live, Arc::clone(&drops)))
        });
    }

    let mut ring0_allocs = Vec::new();
    for _ in 0..10 {
        let (h, _) = alloc_from(&ctrl, 1).unwrap();
        assert_eq!(h.slot_idx(), 0);
        ring0_allocs.push(h);
    }

    let (ring1_alloc, _) = alloc_from(&ctrl, 1).unwrap();
    assert_eq!(ring1_alloc.slot_idx(), 1);

    ring0_allocs.pop();
    let (reused, _) = alloc_from(&ctrl, 1).unwrap();
    assert_eq!(reused.slot_idx(), 0);

    drop(reused);
    drop(ring1_alloc);
    drop(ring0_allocs);
}

#[test]
fn controller_drop_with_external_pins_has_no_leak_or_underflow() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100, 100], policy);

    for top in 0..2 {
        assert_eq!(
            ctrl.try_expand::<()>(ExpandReason::FullAt { observed_top: top }, |_, live| {
                Ok(FakeRing::new(100, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(top + 1)
        );
    }

    let mut pin0 = None;
    let mut pin2 = None;
    let mut temp = Vec::new();
    for _ in 0..6 {
        let (h, _) = alloc_from(&ctrl, 5).unwrap();
        match h.slot_idx() {
            0 if pin0.is_none() => pin0 = Some(h),
            2 if pin2.is_none() => pin2 = Some(h),
            _ => temp.push(h),
        }
    }
    drop(temp);
    assert!(pin0.is_some() && pin2.is_some());

    drop(ctrl);
    assert_eq!(drops.load(Ordering::Relaxed), 1);

    drop(pin0);
    drop(pin2);
    assert_eq!(drops.load(Ordering::Relaxed), 3);
}

#[cfg(all(feature = "std", not(loom), not(miri)))]
#[test]
fn concurrent_stress_expand_quiesce_and_probe() {
    let policy = ElasticPolicy::new()
        .expand_threshold_bps(7_500)
        .quiesce_threshold_bps(6_000)
        .burst_override_bps(9_000)
        .expand_backoff_ops(8)
        .min_ring_hold_ops(4);
    let (ctrl, drops) = make_controller(&[32, 32, 32, 32], policy);
    let ctrl = Arc::new(ctrl);

    let mut handles = Vec::new();
    for _ in 0..4 {
        let ctrl = Arc::clone(&ctrl);
        let drops = Arc::clone(&drops);
        handles.push(std::thread::spawn(move || {
            let mut local = Vec::new();
            for step in 0..200 {
                match alloc_from(&ctrl, 4) {
                    Ok((a, in_backoff)) => {
                        local.push(a);
                        let _ = ctrl
                            .try_expand::<()>(ExpandReason::Threshold { in_backoff }, |_, live| {
                                Ok(FakeRing::new(32, live, Arc::clone(&drops)))
                            });
                    }
                    Err(observed_top) => {
                        let _ = ctrl
                            .try_expand::<()>(ExpandReason::FullAt { observed_top }, |_, live| {
                                Ok(FakeRing::new(32, live, Arc::clone(&drops)))
                            });
                    }
                }
                if step % 3 == 0 {
                    local.clear();
                    let _ = ctrl.maybe_quiesce();
                }
            }
            local.clear();
            let _ = ctrl.maybe_quiesce();
        }));
    }

    for h in handles {
        h.join().unwrap();
    }

    for _ in 0..16 {
        let _ = ctrl.maybe_quiesce();
    }
    let m = ctrl.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.expansions, m.drops);
    assert_eq!(drops.load(Ordering::Relaxed) as u64, m.drops);
}
