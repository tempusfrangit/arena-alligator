//! Multi-ring elastic controller managing `0..max_rings` slots.
//!
//! Enforces the elastic stack invariants:
//! 1. Ring `0` is permanently `Allocating` and never quiesces or drops.
//! 2. `Allocating` rings always form a contiguous prefix `0..=alloc_top`.
//! 3. Only the top allocating ring (`alloc_top >= 1`) may transition
//!    `Allocating -> Quiescing`, and never while `alloc_top + 1` is
//!    `Provisioning`.
//! 4. `Quiescing` rings drain out of order in place via `RingArc`/`RingWeak`
//!    RAII without shifting slots.
//! 5. Re-expansion prefers O(1) `Weak::upgrade()` on a live `Quiescing` ring
//!    before calling the provisioning callback.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::bitmap::CacheAligned;
use crate::elastic::policy::{ElasticPolicy, PlacementPolicy};
use crate::elastic::slot::{RingSlot, RingState, TransitionGuard};
use crate::sync::Arc;
use crate::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use crate::sync::ring_ref::RingArc;

/// Per-slot live-units counter shared between a ring and its controller slot.
///
/// Each slot owns one cache-line-aligned counter for the lifetime of the
/// controller so `total_live` is computed across both `Allocating` and
/// `Quiescing` rings via lock-free relaxed loads without touching `SlotStorage`
/// or upgrading `Weak` references.
#[derive(Clone)]
pub(crate) struct RingLiveCounter(Arc<CacheAligned<AtomicUsize>>);

impl RingLiveCounter {
    fn new() -> Self {
        Self(Arc::new(CacheAligned(AtomicUsize::new(0))))
    }

    /// Record `units` becoming live in this ring.
    #[inline]
    pub(crate) fn add(&self, units: usize) {
        self.0.0.fetch_add(units, Ordering::Relaxed);
    }

    /// Record `units` being released from this ring.
    #[inline]
    pub(crate) fn sub(&self, units: usize) {
        self.0.0.fetch_sub(units, Ordering::Relaxed);
    }

    /// Current live units in this ring.
    #[inline]
    pub(crate) fn load(&self) -> usize {
        self.0.0.load(Ordering::Relaxed)
    }
}

/// Backing ring managed by [`RingController`].
pub(crate) trait ElasticRing: Send + Sync + 'static {
    /// Total capacity of this ring in policy units (slots for Fixed, bytes for
    /// Buddy).
    fn capacity(&self) -> usize;
}

/// Shared atomic counters and anti-thrash state owned by the controller and
/// referenced by [`RingDropHook::drop`].
///
/// Held behind a separate `Arc` from `RingController` so `RingController ->
/// ManagedRing -> ControllerCounters` is a strict DAG with no reference cycle.
struct ControllerCounters {
    quiescing_rings: AtomicUsize,
    draining_capacity: AtomicUsize,
    expansions: AtomicUsize,
    reopens: AtomicUsize,
    quiesces: AtomicUsize,
    drops: AtomicUsize,
    backoff_remaining: CacheAligned<AtomicUsize>,
    expand_backoff_ops: usize,
}

impl ControllerCounters {
    fn new(expand_backoff_ops: usize) -> Self {
        Self {
            quiescing_rings: AtomicUsize::new(0),
            draining_capacity: AtomicUsize::new(0),
            expansions: AtomicUsize::new(0),
            reopens: AtomicUsize::new(0),
            quiesces: AtomicUsize::new(0),
            drops: AtomicUsize::new(0),
            backoff_remaining: CacheAligned(AtomicUsize::new(0)),
            expand_backoff_ops,
        }
    }

    fn on_quiesced_ring_dropped(&self, capacity: usize) {
        self.quiescing_rings.fetch_sub(1, Ordering::Relaxed);
        self.draining_capacity
            .fetch_sub(capacity, Ordering::Relaxed);
        self.drops.fetch_add(1, Ordering::Relaxed);
        if self.expand_backoff_ops > 0 {
            self.backoff_remaining
                .0
                .store(self.expand_backoff_ops, Ordering::Relaxed);
        }
    }
}

/// Drop guard placed AFTER `ring: R` in [`ManagedRing`] so field drop order
/// guarantees `R::drop` (`Dealloc` / `munmap` / `ibv_dereg_mr`) completes
/// before `drops`, `quiescing_rings`, `draining_capacity`, and
/// `expand_backoff_ops` are updated.
struct RingDropHook {
    capacity: usize,
    quiesced: AtomicBool,
    counters: Arc<ControllerCounters>,
}

impl Drop for RingDropHook {
    fn drop(&mut self) {
        if self.quiesced.load(Ordering::Acquire) {
            self.counters.on_quiesced_ring_dropped(self.capacity);
        }
    }
}

/// Wrapper installed inside a [`RingSlot`] that pairs a ring with its
/// post-`Dealloc` drop accounting.
///
/// Field declaration order is load-bearing: `ring` drops BEFORE `drop_hook`.
pub(crate) struct ManagedRing<R: ElasticRing> {
    ring: R,
    slot_idx: usize,
    drop_hook: RingDropHook,
}

impl<R: ElasticRing> ManagedRing<R> {
    fn new(ring: R, slot_idx: usize, capacity: usize, counters: Arc<ControllerCounters>) -> Self {
        Self {
            ring,
            slot_idx,
            drop_hook: RingDropHook {
                capacity,
                quiesced: AtomicBool::new(false),
                counters,
            },
        }
    }

    /// Access the underlying ring.
    #[inline]
    pub(crate) fn ring(&self) -> &R {
        &self.ring
    }

    /// Slot index this ring occupies in `0..max_rings`.
    #[inline]
    pub(crate) fn slot_idx(&self) -> usize {
        self.slot_idx
    }

    /// Capacity of this ring in policy units.
    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.drop_hook.capacity
    }
}

/// Why an allocation caller is asking the controller to evaluate expansion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpandReason {
    /// Preemptive utilization check after a successful allocation.
    ///
    /// Pass the boolean returned by [`RingController::note_alloc_attempt`].
    Threshold { in_backoff: bool },
    /// All active rings up to `observed_top` returned `ArenaFull` (or failed a
    /// Buddy order due to fragmentation).
    ///
    /// Only forces expansion while `alloc_top == observed_top`; if another
    /// thread already expanded past `observed_top`, `try_expand` returns
    /// [`ExpandOutcome::AlreadyExpanded`] so the caller retries `probe_alloc`
    /// on the newly opened ring instead of stampeding across `max_rings`.
    FullAt { observed_top: usize },
}

/// Result of an expansion attempt.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ExpandOutcome<E> {
    /// A new ring was provisioned and opened at `slot_idx`.
    Expanded(usize),
    /// An existing `Quiescing` ring at `slot_idx` was re-opened in O(1).
    Reopened(usize),
    /// Another thread already expanded past `observed_top`; caller should
    /// retry `probe_alloc` on the newly opened ring(s).
    AlreadyExpanded,
    /// All `max_rings` slots are already `Allocating`.
    AtCapacity,
    /// Current utilization (or backoff) does not warrant expansion.
    NotNeeded,
    /// Another thread is already provisioning `alloc_top + 1`.
    AlreadyProvisioning,
    /// The provisioning callback returned an error; the slot was reverted to
    /// `Empty`.
    ProvisionFailed(E),
}

/// Snapshot of ring-level elastic controller metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ElasticRingMetrics {
    /// Count of rings currently in `Allocating` (`alloc_top + 1`).
    pub active_rings: usize,
    /// Count of rings currently in `Quiescing` and not yet dropped.
    pub quiescing_rings: usize,
    /// Configured ring ceiling.
    pub max_rings: usize,
    /// Sum of capacities of `Allocating` rings (in policy units).
    pub active_capacity: usize,
    /// Sum of capacities of `Quiescing` rings still draining (in policy units).
    pub draining_capacity: usize,
    /// Sum of `active_capacity + draining_capacity`.
    pub live_capacity: usize,
    /// Cumulative newly provisioned rings (excluding permanent base ring `0`).
    pub expansions: u64,
    /// Cumulative O(1) `Quiescing -> Allocating` re-opens.
    pub reopens: u64,
    /// Cumulative `Allocating -> Quiescing` transitions.
    pub quiesces: u64,
    /// Cumulative quiesced rings whose backing memory has dropped.
    pub drops: u64,
}

/// Multi-ring elastic state machine controller.
pub(crate) struct RingController<R: ElasticRing> {
    slots: Box<[RingSlot<ManagedRing<R>>]>,
    slot_live: Box<[RingLiveCounter]>,
    /// Pre-validated capacities for rings `0..max_rings`, and prefix sums
    /// `prefix_cap[k] = sum(capacities[0..=k])`.
    capacities: Box<[usize]>,
    prefix_cap: Box<[usize]>,
    policy: ElasticPolicy,
    /// Highest ring index currently in `Allocating`. `0..=alloc_top` are all
    /// `Allocating`.
    alloc_top: CacheAligned<AtomicUsize>,
    /// Round-robin starting cursor across `0..=alloc_top`.
    cursor: CacheAligned<AtomicUsize>,
    /// Remaining frees before the newest active ring is eligible to quiesce.
    hold_remaining: CacheAligned<AtomicUsize>,
    /// Short metadata-only TTAS spinlock serializing controller transitions.
    /// Never held across provisioning callbacks or ring `Drop` (`Dealloc`).
    transition_lock: CacheAligned<AtomicBool>,
    counters: Arc<ControllerCounters>,
}

/// Ensures a `Provisioning` slot reverts to `Empty` if the caller-supplied
/// provisioning callback panics or returns `Err`.
struct ProvisionGuard<'a, R: ElasticRing> {
    controller: &'a RingController<R>,
    slot_idx: usize,
    armed: bool,
}

impl<'a, R: ElasticRing> ProvisionGuard<'a, R> {
    fn new(controller: &'a RingController<R>, slot_idx: usize) -> Self {
        Self {
            controller,
            slot_idx,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<R: ElasticRing> Drop for ProvisionGuard<'_, R> {
    fn drop(&mut self) {
        if self.armed {
            let guard = TransitionGuard::acquire(&self.controller.transition_lock.0);
            self.controller.slots[self.slot_idx].abort_provisioning(&guard);
        }
    }
}

impl<R: ElasticRing> RingController<R> {
    /// Create a controller with permanent base ring `0` and pre-validated
    /// capacities for `0..max_rings`.
    ///
    /// `base_ring_builder` receives slot `0`'s [`RingLiveCounter`] so the base
    /// ring updates the exact counter the controller reads.
    pub(crate) fn new(
        capacities: Box<[usize]>,
        policy: ElasticPolicy,
        base_ring_builder: impl FnOnce(RingLiveCounter) -> R,
    ) -> Self {
        assert!(!capacities.is_empty(), "max_rings must be at least 1");
        assert_eq!(policy.validate(), Ok(()), "elastic policy must be valid");

        let max_rings = capacities.len();
        let mut prefix_cap = Vec::with_capacity(max_rings);
        let mut sum: usize = 0;
        for &cap in capacities.iter() {
            sum = sum
                .checked_add(cap)
                .expect("pre-validated ring capacities must not overflow usize");
            prefix_cap.push(sum);
        }

        let counters = Arc::new(ControllerCounters::new(policy.get_expand_backoff_ops()));

        let mut slot_live = Vec::with_capacity(max_rings);
        for _ in 0..max_rings {
            slot_live.push(RingLiveCounter::new());
        }

        let base_ring = base_ring_builder(slot_live[0].clone());
        assert_eq!(
            base_ring.capacity(),
            capacities[0],
            "base ring capacity must match pre-validated geometry"
        );
        let base_managed = RingArc::new(ManagedRing::new(
            base_ring,
            0,
            capacities[0],
            Arc::clone(&counters),
        ));

        let mut slots = Vec::with_capacity(max_rings);
        slots.push(RingSlot::new_allocating(base_managed));
        for _ in 1..max_rings {
            slots.push(RingSlot::new_empty());
        }

        Self {
            slots: slots.into_boxed_slice(),
            slot_live: slot_live.into_boxed_slice(),
            capacities,
            prefix_cap: prefix_cap.into_boxed_slice(),
            policy,
            alloc_top: CacheAligned(AtomicUsize::new(0)),
            cursor: CacheAligned(AtomicUsize::new(0)),
            hold_remaining: CacheAligned(AtomicUsize::new(0)),
            transition_lock: CacheAligned(AtomicBool::new(false)),
            counters,
        }
    }

    /// Configured ring ceiling (`max_rings`).
    #[inline]
    pub(crate) fn max_rings(&self) -> usize {
        self.slots.len()
    }

    /// Current highest allocating ring index (`0..max_rings`).
    #[inline]
    pub(crate) fn alloc_top(&self) -> usize {
        self.alloc_top.0.load(Ordering::Acquire)
    }

    /// Current lifecycle state of `slot_idx`.
    #[cfg(test)]
    pub(crate) fn slot_state(&self, slot_idx: usize) -> RingState {
        self.slots[slot_idx].state()
    }

    /// Sum of live units across all slots (both `Allocating` and `Quiescing`).
    #[inline]
    pub(crate) fn total_live(&self) -> usize {
        self.slot_live
            .iter()
            .fold(0usize, |acc, c| acc.saturating_add(c.load()))
    }

    /// Record one allocation attempt against the post-drop expansion backoff
    /// window, returning `true` if this allocation was still inside backoff.
    ///
    /// With `expand_backoff_ops(N)`, exactly `N` allocation attempts observe
    /// `true` after a ring drop, matching `min_ring_hold_ops(N)`. Performs a
    /// pure read-only relaxed load when no backoff is active.
    #[inline]
    pub(crate) fn note_alloc_attempt(&self) -> bool {
        saturating_dec(&self.counters.backoff_remaining.0) > 0
    }

    /// Probe active rings `0..=alloc_top` according to the configured
    /// [`PlacementPolicy`], invoking `f` with a shared `&RingArc<ManagedRing<R>>`
    /// while pinned by a [`SlotEntrant`](crate::elastic::slot::SlotEntrant).
    ///
    /// Returns `Ok(val)` on hit, or `Err(observed_top)` when every ring in
    /// `0..=observed_top` returned `None`. Pass `observed_top` into
    /// [`ExpandReason::FullAt`] to prevent N-thread over-expansion stampedes.
    ///
    /// When `alloc_top == 0`, probes ring `0` directly without touching the
    /// round-robin cursor. Slots that transition to `Quiescing` concurrently
    /// are skipped lock-free via `enter() == None`.
    ///
    /// The entrant guard is always dropped before `probe_alloc` returns, so
    /// callers can safely invoke [`try_expand`](Self::try_expand) immediately
    /// afterward without violating lock ordering.
    pub(crate) fn probe_alloc<T>(
        &self,
        mut f: impl FnMut(&RingArc<ManagedRing<R>>) -> Option<T>,
    ) -> Result<T, usize> {
        let top = self.alloc_top.0.load(Ordering::Acquire);
        if top == 0 {
            if let Some(entrant) = self.slots[0].enter()
                && let Some(val) = entrant.with_ring(&mut f)
            {
                return Ok(val);
            }
            return Err(0);
        }

        let count = top + 1;
        let start = match self.policy.get_placement() {
            PlacementPolicy::RoundRobin => self.cursor.0.fetch_add(1, Ordering::Relaxed) % count,
            PlacementPolicy::FirstFit => 0,
        };
        for offset in 0..count {
            let idx = (start + offset) % count;
            if let Some(entrant) = self.slots[idx].enter()
                && let Some(val) = entrant.with_ring(&mut f)
            {
                return Ok(val);
            }
        }
        Err(top)
    }

    /// Evaluate whether expansion is needed and, if so, either re-open
    /// `alloc_top + 1` via `Weak::upgrade()` or provision a new ring
    /// single-flight outside `TransitionGuard`.
    pub(crate) fn try_expand<E>(
        &self,
        reason: ExpandReason,
        provision: impl FnOnce(usize, RingLiveCounter) -> Result<R, E>,
    ) -> ExpandOutcome<E> {
        // Lock-free fast pre-check before touching `transition_lock`.
        let top = self.alloc_top.0.load(Ordering::Acquire);
        match self.check_expand_needed(top, reason) {
            ExpandOutcome::Expanded(_) => {}
            other => return other,
        }

        // Metadata-only critical section to claim `target = top + 1`.
        let target = {
            let guard = TransitionGuard::acquire(&self.transition_lock.0);
            let top = self.alloc_top.0.load(Ordering::Acquire);
            match self.check_expand_needed(top, reason) {
                ExpandOutcome::Expanded(_) => {}
                other => return other,
            }

            let target = top + 1;
            match self.slots[target].state() {
                RingState::Provisioning => return ExpandOutcome::AlreadyProvisioning,
                RingState::Quiescing => {
                    match self.slots[target].reopen_or_begin_provisioning(&guard) {
                        Ok(arc) => {
                            arc.drop_hook.quiesced.store(false, Ordering::Release);
                            self.counters.reopens.fetch_add(1, Ordering::Relaxed);
                            self.hold_remaining
                                .0
                                .store(self.policy.get_min_ring_hold_ops(), Ordering::Relaxed);
                            // Advance `alloc_top` BEFORE decrementing draining
                            // counters so concurrent `metrics()` snapshots
                            // never under-report reserved memory.
                            self.alloc_top.0.store(target, Ordering::Release);
                            self.counters
                                .quiescing_rings
                                .fetch_sub(1, Ordering::Relaxed);
                            self.counters
                                .draining_capacity
                                .fetch_sub(arc.capacity(), Ordering::Relaxed);
                            return ExpandOutcome::Reopened(target);
                        }
                        Err(()) => target,
                    }
                }
                RingState::Empty => {
                    self.slots[target].begin_provisioning_from_empty(&guard);
                    target
                }
                RingState::Allocating => {
                    unreachable!("slot alloc_top + 1 cannot be Allocating under TransitionGuard")
                }
            }
        };

        // Run the caller provisioning callback OUTSIDE `TransitionGuard`.
        // `ProvisionGuard` reverts the slot to `Empty` if `provision` panics
        // or returns `Err`.
        let mut provision_guard = ProvisionGuard::new(self, target);
        let ring = match provision(target, self.slot_live[target].clone()) {
            Ok(ring) => ring,
            Err(err) => return ExpandOutcome::ProvisionFailed(err),
        };
        assert_eq!(
            ring.capacity(),
            self.capacities[target],
            "provisioned ring capacity must match pre-validated geometry"
        );
        let managed = RingArc::new(ManagedRing::new(
            ring,
            target,
            self.capacities[target],
            Arc::clone(&self.counters),
        ));

        {
            let guard = TransitionGuard::acquire(&self.transition_lock.0);
            provision_guard.disarm();
            // `quiesce()` refuses to quiesce `alloc_top` while `alloc_top + 1`
            // is `Provisioning`, so `target == alloc_top + 1` is invariant.
            assert_eq!(self.alloc_top.0.load(Ordering::Acquire) + 1, target);
            self.slots[target].finish_provisioning(managed, &guard);
            self.counters.expansions.fetch_add(1, Ordering::Relaxed);
            self.hold_remaining
                .0
                .store(self.policy.get_min_ring_hold_ops(), Ordering::Relaxed);
            self.alloc_top.0.store(target, Ordering::Release);
        }

        ExpandOutcome::Expanded(target)
    }

    /// Evaluate whether `reason` permits expanding above `top`. Returns
    /// `ExpandOutcome::Expanded(top + 1)` as a proceed sentinel when expansion
    /// should continue.
    #[inline]
    fn check_expand_needed<E>(&self, top: usize, reason: ExpandReason) -> ExpandOutcome<E> {
        if let ExpandReason::FullAt { observed_top } = reason
            && top > observed_top
        {
            return ExpandOutcome::AlreadyExpanded;
        }
        if top + 1 >= self.max_rings() {
            return ExpandOutcome::AtCapacity;
        }
        if let ExpandReason::Threshold { in_backoff } = reason
            && !self
                .policy
                .should_expand(self.total_live(), self.prefix_cap[top], in_backoff)
        {
            return ExpandOutcome::NotNeeded;
        }
        ExpandOutcome::Expanded(top + 1)
    }

    /// Evaluate whether the top allocating ring(s) should quiesce after a free
    /// / buffer drop.
    ///
    /// Cascades strictly top-down (bounded to at most `max_rings - 1` steps so
    /// concurrent re-expansions cannot livelock a single caller) while
    /// `alloc_top >= 1` and `total_live` fits within `0..alloc_top` below
    /// `quiesce_threshold_bps`. Drops downgraded `RingArc`s outside
    /// `TransitionGuard` so `Dealloc` never runs under the lock.
    ///
    /// Returns the number of rings transitioned `Allocating -> Quiescing`.
    pub(crate) fn maybe_quiesce(&self) -> usize {
        let top = self.alloc_top.0.load(Ordering::Acquire);
        if top == 0 {
            return 0;
        }

        // Decrement the new-ring hold window if active; skip quiesce while
        // still inside the hold window (`min_ring_hold_ops` frees suppressed).
        if saturating_dec(&self.hold_remaining.0) > 0 {
            return 0;
        }

        // Fast pre-check before acquiring `transition_lock`.
        if !self
            .policy
            .should_quiesce(self.total_live(), self.prefix_cap[top - 1])
        {
            return 0;
        }

        let mut quiesced_count = 0;
        let mut max_slot = self.max_rings();
        while let Some((k, dropped_arc)) = self.try_quiesce_top_once(max_slot) {
            // Drop outside `TransitionGuard` so any immediate `Dealloc` /
            // `RingDropHook::drop` runs unlocked.
            drop(dropped_arc);
            quiesced_count += 1;
            max_slot = k;
            if k <= 1 {
                break;
            }
        }
        quiesced_count
    }

    /// Attempt to quiesce the single current `alloc_top` ring (strictly below
    /// `max_slot`) under `TransitionGuard`, returning `(k, arc)` for unlocked
    /// drop.
    fn try_quiesce_top_once(&self, max_slot: usize) -> Option<(usize, RingArc<ManagedRing<R>>)> {
        let guard = TransitionGuard::acquire(&self.transition_lock.0);
        let k = self.alloc_top.0.load(Ordering::Acquire);
        if k == 0 || k >= max_slot {
            return None;
        }

        // Preserve Invariant 2: never quiesce `k` while `k + 1` is actively
        // provisioning on top of it.
        if k + 1 < self.max_rings() && self.slots[k + 1].state() == RingState::Provisioning {
            return None;
        }

        if self.hold_remaining.0.load(Ordering::Relaxed) > 0 {
            return None;
        }

        if !self
            .policy
            .should_quiesce(self.total_live(), self.prefix_cap[k - 1])
        {
            return None;
        }

        // Publish draining counters before decrementing `alloc_top` so
        // concurrent `metrics()` snapshots never under-report reserved memory.
        let cap = self.capacities[k];
        self.counters
            .quiescing_rings
            .fetch_add(1, Ordering::Relaxed);
        self.counters
            .draining_capacity
            .fetch_add(cap, Ordering::Relaxed);
        self.counters.quiesces.fetch_add(1, Ordering::Relaxed);

        // Remove `k` from the active prefix first so new probes stop targeting
        // it, then quiesce slot `k` (waiting for any active entrants to exit).
        self.alloc_top.0.store(k - 1, Ordering::Release);
        let arc = self.slots[k].quiesce(&guard);
        arc.drop_hook.quiesced.store(true, Ordering::Release);
        Some((k, arc))
    }

    /// Snapshot current ring-level metrics.
    pub(crate) fn metrics(&self) -> ElasticRingMetrics {
        let top = self.alloc_top.0.load(Ordering::Acquire);
        let active_rings = top + 1;
        let active_capacity = self.prefix_cap[top];
        let quiescing_rings = self.counters.quiescing_rings.load(Ordering::Relaxed);
        let draining_capacity = self.counters.draining_capacity.load(Ordering::Relaxed);

        ElasticRingMetrics {
            active_rings,
            quiescing_rings,
            max_rings: self.max_rings(),
            active_capacity,
            draining_capacity,
            live_capacity: active_capacity.saturating_add(draining_capacity),
            expansions: self.counters.expansions.load(Ordering::Relaxed) as u64,
            reopens: self.counters.reopens.load(Ordering::Relaxed) as u64,
            quiesces: self.counters.quiesces.load(Ordering::Relaxed) as u64,
            drops: self.counters.drops.load(Ordering::Relaxed) as u64,
        }
    }
}

/// Atomically decrements `counter` if non-zero, returning the previous value.
///
/// Performs a pure relaxed load when already `0` to avoid cache-line writes on
/// steady-state hot paths.
#[inline]
fn saturating_dec(counter: &AtomicUsize) -> usize {
    let mut cur = counter.load(Ordering::Relaxed);
    while cur > 0 {
        match counter.compare_exchange_weak(cur, cur - 1, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(prev) => return prev,
            Err(actual) => cur = actual,
        }
    }
    0
}
