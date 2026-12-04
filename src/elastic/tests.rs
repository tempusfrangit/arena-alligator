use alloc::vec;
use alloc::vec::Vec;

use crate::elastic::{
    ElasticPolicy, ElasticRing, ExpandOutcome, ManagedRing, PlacementPolicy, RingController,
    RingLiveCounter, RingState,
};
use crate::sync::Arc;
use crate::sync::atomic::{AtomicUsize, Ordering};
use crate::sync::ring_ref::RingArc;

/// Lightweight test ring tracking live units and Drop execution.
struct FakeRing {
    capacity: usize,
    live: RingLiveCounter,
    dropped_counter: Arc<AtomicUsize>,
}

impl FakeRing {
    fn new(capacity: usize, live: RingLiveCounter, dropped_counter: Arc<AtomicUsize>) -> Self {
        Self {
            capacity,
            live,
            dropped_counter,
        }
    }

    fn try_claim(&self, units: usize) -> bool {
        let mut cur = self.live.load();
        loop {
            if cur.saturating_add(units) > self.capacity {
                return false;
            }
            // Test-only atomic update via `live.add` when single-threaded or
            // bounded; for concurrent claims we use a simple CAS loop below.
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

fn alloc_from(controller: &RingController<FakeRing>, units: usize) -> Option<FakeAlloc> {
    controller.note_alloc_attempt();
    controller.probe_alloc(|managed| {
        if managed.ring().try_claim(units) {
            Some(FakeAlloc {
                ring: managed.clone(),
                units,
            })
        } else {
            None
        }
    })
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
fn expand_at_threshold_and_respect_hysteresis_band() {
    let policy = ElasticPolicy::new()
        .expand_threshold_bps(8_000)
        .quiesce_threshold_bps(7_500)
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    // 79% -> below 80% threshold
    let a = alloc_from(&ctrl, 79).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(false, |_, _| unreachable!()),
        ExpandOutcome::NotNeeded
    );

    // +1 -> 80% -> expands ring 1
    let b = alloc_from(&ctrl, 1).unwrap();
    let res = ctrl.try_expand::<()>(false, |_, live| {
        Ok(FakeRing::new(100, live, Arc::clone(&drops)))
    });
    assert_eq!(res, ExpandOutcome::Expanded(1));
    assert_eq!(ctrl.alloc_top(), 1);
    assert_eq!(ctrl.slot_state(1), RingState::Allocating);

    // Drop to 75% (within hysteresis band: 75% is NOT strictly below 75%)
    drop(b);
    // Keep 75 live
    drop(a);
    let c = alloc_from(&ctrl, 75).unwrap();
    assert_eq!(ctrl.maybe_quiesce(), 0);
    assert_eq!(ctrl.alloc_top(), 1);

    // Drop to 74% -> strictly below 75% -> quiesces ring 1
    drop(c);
    let d = alloc_from(&ctrl, 74).unwrap();
    assert_eq!(ctrl.maybe_quiesce(), 1);
    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(ctrl.slot_state(1), RingState::Quiescing);

    // If `d` landed on ring 0, ring 1 already had 0 live and dropped immediately.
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

    let a = alloc_from(&ctrl, 80).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(false, |_, live| {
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
    let b = alloc_from(&ctrl, 85).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(false, |_, _| unreachable!()),
        ExpandOutcome::NotNeeded
    );

    // Push to 90%: burst override bypasses backoff immediately!
    let c = alloc_from(&ctrl, 5).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(false, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(ctrl.metrics().expansions, 2);

    drop(c);
    drop(b);
}

#[test]
fn backoff_expires_after_configured_alloc_attempts() {
    let policy = ElasticPolicy::new()
        .expand_threshold_bps(8_000)
        .quiesce_threshold_bps(7_500)
        .burst_override_bps(9_500)
        .expand_backoff_ops(2)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    let a = alloc_from(&ctrl, 80).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(false, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    drop(a);
    assert_eq!(ctrl.maybe_quiesce(), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 1);

    // Attempt 1 (backoff 2 -> 1): 80% still suppressed
    let h1 = alloc_from(&ctrl, 80).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(false, |_, _| unreachable!()),
        ExpandOutcome::NotNeeded
    );

    // Attempt 2 (backoff 1 -> 0): backoff now expired, 81% expands!
    let h2 = alloc_from(&ctrl, 1).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(false, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );

    drop(h2);
    drop(h1);
}

#[test]
fn forced_expansion_bypasses_thresholds_and_backoff() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(100)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    // Only 10% live, yet forced expansion (simulating Buddy fragmentation) opens ring 1.
    let _a = alloc_from(&ctrl, 10).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(true, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(ctrl.alloc_top(), 1);
}

#[test]
fn reopen_quiescing_ring_avoids_provisioning() {
    let policy = ElasticPolicy::new()
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0);
    let (ctrl, drops) = make_controller(&[100, 100], policy);

    let a = alloc_from(&ctrl, 80).unwrap();
    assert_eq!(
        ctrl.try_expand::<()>(false, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );

    // Force a pin onto ring 1 by filling ring 0 completely first.
    let fill0 = alloc_from(&ctrl, 20).unwrap();
    let pin1 = alloc_from(&ctrl, 10).unwrap();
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
    let burst = alloc_from(&ctrl, 70).unwrap();
    let outcome = ctrl.try_expand::<()>(false, |_, _| {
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

    // Open rings 1 and 2 via forced expansion.
    assert_eq!(
        ctrl.try_expand::<()>(true, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(
        ctrl.try_expand::<()>(true, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(2)
    );

    // Fill rings 0 and 1 so we definitely obtain a pin on ring 2, then release rings 0 and 1.
    let mut held = Vec::new();
    let mut pin2 = None;
    for _ in 0..3 {
        let h = alloc_from(&ctrl, 100).unwrap();
        if h.slot_idx() == 2 {
            pin2 = Some(h);
        } else {
            held.push(h);
        }
    }
    let pin2 = pin2.expect("must have allocated on ring 2");
    // Drop ring 0 and ring 1 allocations, leaving only a small pin on ring 2.
    drop(held);
    // Replace the 100-unit pin with a 10-unit pin on ring 2 by using its live counter directly:
    // Actually drop pin2 only after we verify quiescing; 100 units < 75% of cap(0..2)=200 ->
    // ring 2 quiesces; then 100 is >= 75% of cap(0..1)=100 -> ring 1 stays until total_live < 75.
    // Let's release 90 units on ring 2 to simulate a 10-unit pinned Bytes on ring 2.
    pin2.ring.ring().live.sub(90);
    // Adjust pin2's drop amount to match remaining 10 units.
    let mut pin2 = pin2;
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
        ctrl.try_expand::<()>(true, |idx, live| {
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
        ctrl.try_expand::<()>(true, |_, _| {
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
            ctrl.try_expand::<()>(true, |idx, live| {
                assert_eq!(idx, expected);
                Ok(FakeRing::new(100, live, Arc::clone(&drops)))
            }),
            ExpandOutcome::Expanded(expected)
        );
    }
    assert_eq!(ctrl.alloc_top(), 3);
    assert_eq!(
        ctrl.try_expand::<()>(true, |_, _| unreachable!()),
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
        ctrl.try_expand(true, |_, _| Err("oom")),
        ExpandOutcome::ProvisionFailed("oom")
    );
    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(ctrl.slot_state(1), RingState::Empty);
    assert_eq!(ctrl.metrics().expansions, 0);

    // Subsequent expansion succeeds cleanly.
    assert_eq!(
        ctrl.try_expand::<()>(true, |_, live| {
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
        let _ = ctrl.try_expand::<()>(true, |_, _| panic!("callback boom"));
    }));
    assert!(panicked.is_err());
    assert_eq!(ctrl.alloc_top(), 0);
    assert_eq!(ctrl.slot_state(1), RingState::Empty);

    // Controller is not wedged: next expansion succeeds.
    assert_eq!(
        ctrl.try_expand::<()>(true, |_, live| {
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

    for _ in 0..2 {
        let _ = ctrl.try_expand::<()>(true, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        });
    }

    let mut hits = vec![0usize; 3];
    let mut allocs = Vec::new();
    for _ in 0..30 {
        let h = alloc_from(&ctrl, 1).unwrap();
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

    for _ in 0..2 {
        let _ = ctrl.try_expand::<()>(true, |_, live| {
            Ok(FakeRing::new(10, live, Arc::clone(&drops)))
        });
    }

    // First 10 single-unit allocations must all land on ring 0.
    let mut ring0_allocs = Vec::new();
    for _ in 0..10 {
        let h = alloc_from(&ctrl, 1).unwrap();
        assert_eq!(h.slot_idx(), 0);
        ring0_allocs.push(h);
    }

    // Next allocation overflows to ring 1, leaving ring 2 untouched.
    let ring1_alloc = alloc_from(&ctrl, 1).unwrap();
    assert_eq!(ring1_alloc.slot_idx(), 1);

    // Freeing one slot on ring 0 lets the next allocation land back on ring 0.
    ring0_allocs.pop();
    let reused = alloc_from(&ctrl, 1).unwrap();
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

    assert_eq!(
        ctrl.try_expand::<()>(true, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(1)
    );
    assert_eq!(
        ctrl.try_expand::<()>(true, |_, live| {
            Ok(FakeRing::new(100, live, Arc::clone(&drops)))
        }),
        ExpandOutcome::Expanded(2)
    );

    // Pin ring 0 and ring 2; quiesce ring 2 while ring 1 stays Allocating.
    let mut pin0 = None;
    let mut pin2 = None;
    let mut temp = Vec::new();
    for _ in 0..6 {
        let h = alloc_from(&ctrl, 5).unwrap();
        match h.slot_idx() {
            0 if pin0.is_none() => pin0 = Some(h),
            2 if pin2.is_none() => pin2 = Some(h),
            _ => temp.push(h),
        }
    }
    drop(temp);
    assert!(pin0.is_some() && pin2.is_some());

    // Drop the entire controller while external allocations still live.
    drop(ctrl);
    // Ring 1 had no external pin, so it dropped with the controller.
    assert_eq!(drops.load(Ordering::Relaxed), 1);

    // Dropping external allocations drops rings 0 and 2 cleanly.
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
                if let Some(a) = alloc_from(&ctrl, 4) {
                    local.push(a);
                    let _ = ctrl.try_expand::<()>(false, |_, live| {
                        Ok(FakeRing::new(32, live, Arc::clone(&drops)))
                    });
                } else {
                    let _ = ctrl.try_expand::<()>(true, |_, live| {
                        Ok(FakeRing::new(32, live, Arc::clone(&drops)))
                    });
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

    // Drain any residual hold window and verify all higher rings collapse cleanly.
    for _ in 0..16 {
        let _ = ctrl.maybe_quiesce();
    }
    let m = ctrl.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.expansions, m.drops);
    assert_eq!(drops.load(Ordering::Relaxed) as u64, m.drops);
}
