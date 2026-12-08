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
use crate::elastic::slot::{ReopenOutcome, RingSlot, RingState, TransitionGuard};
use crate::sync::Arc;
use crate::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

const BITS_PER_WORD: usize = usize::BITS as usize;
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

/// Async wake target invoked when a quiescing ring finishes deallocation
/// while another caller was blocked waiting to reuse that slot index.
#[cfg(feature = "async-alloc")]
pub(crate) enum TeardownWake {
    Fixed {
        wake_handle: crate::async_alloc::WakeHandle,
        waiting: Arc<AtomicUsize>,
    },
    Buddy {
        wake_handle: crate::async_alloc::BuddyWakeHandle,
        waiting: Arc<AtomicUsize>,
        global_max_order: usize,
    },
}

#[cfg(feature = "async-alloc")]
impl TeardownWake {
    fn wake_if_waiting(&self) {
        crate::sync::atomic::fence(Ordering::SeqCst);
        match self {
            TeardownWake::Fixed {
                wake_handle,
                waiting,
            } => {
                if waiting.load(Ordering::SeqCst) > 0 {
                    crate::async_alloc::wake_containing_secondary_panic(|| wake_handle.wake());
                }
            }
            TeardownWake::Buddy {
                wake_handle,
                waiting,
                global_max_order,
            } => {
                if waiting.load(Ordering::SeqCst) > 0 {
                    crate::async_alloc::wake_containing_secondary_panic(|| {
                        wake_handle.wake(*global_max_order);
                    });
                }
            }
        }
    }
}

/// Shared atomic counters and anti-thrash state owned by the controller and
/// referenced by [`RingDropHook::drop`].
///
/// Held behind a separate `Arc` from `RingController` so `RingController ->
/// ManagedRing -> ControllerCounters` is a strict DAG with no reference cycle.
struct ControllerCounters {
    /// Highest ring index currently in `Allocating`. `0..=alloc_top` are all
    /// `Allocating`. Stored in `ControllerCounters` so `ManagedRing` holders
    /// can check `has_quiesce_candidate()` / `can_expand()` with a single
    /// Acquire load without upgrading `RingWeak<RingController>`.
    alloc_top: CacheAligned<AtomicUsize>,
    #[cfg(feature = "async-alloc")]
    max_rings: usize,
    quiescing_rings: AtomicUsize,
    draining_capacity: AtomicUsize,
    /// Total backing capacity currently allocated across all `Allocating` and
    /// `Quiescing` rings (in policy units). Maintained independently of
    /// `alloc_top` and `draining_capacity` so concurrent `metrics()` snapshots
    /// never dip across `Quiescing -> Allocating` re-opens or quiesces.
    live_capacity: AtomicUsize,
    expansions: AtomicUsize,
    reopens: AtomicUsize,
    quiesces: AtomicUsize,
    drops: AtomicUsize,
    provision_failures: AtomicUsize,
    backoff_remaining: CacheAligned<AtomicUsize>,
    provision_backoff_remaining: CacheAligned<AtomicUsize>,
    expand_backoff_ops: usize,
    /// Packed bitset of rings currently in `Quiescing` (`1` bit per slot).
    /// Allows `total_live()` to visit only actually-draining rings after a
    /// high-ring burst instead of scanning every slot up to `high_water_slot`.
    quiescing_bits: Box<[AtomicUsize]>,
    /// `true` once the previous generation at `slot_idx` has completed
    /// `R::drop` (`Dealloc::dealloc`), gating slot index reuse so live backing
    /// regions never exceed `max_rings`.
    slot_teardown_done: Box<[AtomicBool]>,
    /// Set when an expansion attempt observed a slot still inside `Dealloc`,
    /// so `RingDropHook::drop` wakes parked async waiters once deallocation
    /// finishes.
    teardown_contention: AtomicBool,
    #[cfg(feature = "async-alloc")]
    teardown_wake: Option<TeardownWake>,
}

impl ControllerCounters {
    fn new(
        max_rings: usize,
        base_capacity: usize,
        expand_backoff_ops: usize,
        #[cfg(feature = "async-alloc")] teardown_wake: Option<TeardownWake>,
    ) -> Self {
        let mut slot_teardown_done = Vec::with_capacity(max_rings);
        for _ in 0..max_rings {
            slot_teardown_done.push(AtomicBool::new(true));
        }
        let quiescing_word_count = max_rings.div_ceil(BITS_PER_WORD);
        let mut quiescing_bits = Vec::with_capacity(quiescing_word_count);
        for _ in 0..quiescing_word_count {
            quiescing_bits.push(AtomicUsize::new(0));
        }
        Self {
            alloc_top: CacheAligned(AtomicUsize::new(0)),
            #[cfg(feature = "async-alloc")]
            max_rings,
            quiescing_rings: AtomicUsize::new(0),
            draining_capacity: AtomicUsize::new(0),
            live_capacity: AtomicUsize::new(base_capacity),
            expansions: AtomicUsize::new(0),
            reopens: AtomicUsize::new(0),
            quiesces: AtomicUsize::new(0),
            drops: AtomicUsize::new(0),
            provision_failures: AtomicUsize::new(0),
            backoff_remaining: CacheAligned(AtomicUsize::new(0)),
            provision_backoff_remaining: CacheAligned(AtomicUsize::new(0)),
            expand_backoff_ops,
            quiescing_bits: quiescing_bits.into_boxed_slice(),
            slot_teardown_done: slot_teardown_done.into_boxed_slice(),
            teardown_contention: AtomicBool::new(false),
            #[cfg(feature = "async-alloc")]
            teardown_wake,
        }
    }

    #[inline]
    fn set_quiescing_bit(&self, slot_idx: usize) {
        self.quiescing_bits[slot_idx / BITS_PER_WORD]
            .fetch_or(1usize << (slot_idx % BITS_PER_WORD), Ordering::Release);
    }

    #[inline]
    fn clear_quiescing_bit(&self, slot_idx: usize) {
        self.quiescing_bits[slot_idx / BITS_PER_WORD]
            .fetch_and(!(1usize << (slot_idx % BITS_PER_WORD)), Ordering::Release);
    }

    fn on_quiesced_ring_dropped(&self, slot_idx: usize, capacity: usize) {
        self.clear_quiescing_bit(slot_idx);
        self.quiescing_rings.fetch_sub(1, Ordering::Release);
        self.draining_capacity
            .fetch_sub(capacity, Ordering::Relaxed);
        self.live_capacity.fetch_sub(capacity, Ordering::Relaxed);
        self.drops.fetch_add(1, Ordering::Relaxed);
        if self.expand_backoff_ops > 0 {
            self.backoff_remaining
                .0
                .store(self.expand_backoff_ops, Ordering::Relaxed);
        }
    }

    fn on_provision_failed(&self) {
        self.provision_failures.fetch_add(1, Ordering::Relaxed);
        if self.expand_backoff_ops > 0 {
            self.backoff_remaining
                .0
                .store(self.expand_backoff_ops, Ordering::Relaxed);
            self.provision_backoff_remaining
                .0
                .store(self.expand_backoff_ops, Ordering::Relaxed);
        }
    }
}

/// Drop guard placed AFTER `ring: R` in [`ManagedRing`] so field drop order
/// guarantees `R::drop` (`Dealloc` / `munmap` / `ibv_dereg_mr`) completes
/// before `drops`, `quiescing_rings`, `draining_capacity`,
/// `expand_backoff_ops`, and `slot_teardown_done` are updated.
struct RingDropHook {
    slot_idx: usize,
    capacity: usize,
    quiesced: AtomicBool,
    counters: Arc<ControllerCounters>,
}

impl Drop for RingDropHook {
    fn drop(&mut self) {
        if self.quiesced.load(Ordering::Acquire) {
            self.counters
                .on_quiesced_ring_dropped(self.slot_idx, self.capacity);
        }
        // Publish teardown completion strictly AFTER `R::drop` (`Dealloc`) has
        // finished (even if `R::drop` panicked) so `reopen_or_begin_provisioning`
        // never overlaps two backing regions on the same slot index.
        self.counters.slot_teardown_done[self.slot_idx].store(true, Ordering::SeqCst);
        if self
            .counters
            .teardown_contention
            .swap(false, Ordering::SeqCst)
        {
            #[cfg(feature = "async-alloc")]
            if let Some(wake) = &self.counters.teardown_wake {
                wake.wake_if_waiting();
            }
        }
    }
}

/// Wrapper installed inside a [`RingSlot`] that pairs a ring with its
/// post-`Dealloc` drop accounting.
///
/// Field declaration order is load-bearing: `ring` drops BEFORE `drop_hook`.
pub(crate) struct ManagedRing<R: ElasticRing> {
    ring: R,
    drop_hook: RingDropHook,
}

impl<R: ElasticRing> ManagedRing<R> {
    fn new(ring: R, slot_idx: usize, capacity: usize, counters: Arc<ControllerCounters>) -> Self {
        counters.slot_teardown_done[slot_idx].store(false, Ordering::Relaxed);
        Self {
            ring,
            drop_hook: RingDropHook {
                slot_idx,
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
    #[cfg(test)]
    #[inline]
    pub(crate) fn slot_idx(&self) -> usize {
        self.drop_hook.slot_idx
    }

    /// Capacity of this ring in policy units.
    #[inline]
    pub(crate) fn capacity(&self) -> usize {
        self.drop_hook.capacity
    }

    /// Returns `true` when at least one expansion ring (`alloc_top >= 1`) is
    /// currently `Allocating` and therefore eligible to quiesce.
    #[inline]
    pub(crate) fn has_quiesce_candidate(&self) -> bool {
        self.drop_hook.counters.alloc_top.0.load(Ordering::Acquire) > 0
    }

    /// Returns `true` when `alloc_top + 1 < max_rings` (additional rings can
    /// still be opened or provisioned).
    #[cfg(feature = "async-alloc")]
    #[inline]
    pub(crate) fn can_expand(&self) -> bool {
        self.drop_hook.counters.alloc_top.0.load(Ordering::Acquire) + 1
            < self.drop_hook.counters.max_rings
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
    /// The previous ring at `alloc_top + 1` has dropped its last strong
    /// reference but its backing deallocation (`Dealloc::dealloc`) has not yet
    /// completed, so the slot cannot be reused without exceeding `max_rings`.
    Draining,
    /// The provisioning callback returned an error; the slot was reverted to
    /// `Empty`.
    ProvisionFailed(E),
    /// Metadata allocation for the managed ring wrapper failed; the freshly
    /// provisioned ring was dropped (`Dealloc::dealloc` ran) and the slot was
    /// reverted to `Empty`.
    OutOfMemory,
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
    /// Total currently allocated backing capacity across `Allocating` and
    /// `Quiescing` rings (in policy units).
    pub live_capacity: usize,
    /// Cumulative newly provisioned rings (excluding permanent base ring `0`).
    pub expansions: u64,
    /// Cumulative O(1) `Quiescing -> Allocating` re-opens.
    pub reopens: u64,
    /// Cumulative `Allocating -> Quiescing` transitions.
    pub quiesces: u64,
    /// Cumulative quiesced rings whose backing memory has dropped.
    pub drops: u64,
    /// Cumulative ring provisioning failures (provider errors and metadata OOM).
    pub provision_failures: u64,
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
    /// Highest ring index ever provisioned. Bounds `quiescing_bits` word scans
    /// `quiescing_rings > 0` so unopened rings up to `max_rings` are never
    /// touched.
    high_water_slot: CacheAligned<AtomicUsize>,
    /// Round-robin starting cursor across `0..=alloc_top`.
    cursor: CacheAligned<AtomicUsize>,
    /// Remaining frees before the newest active ring is eligible to quiesce.
    hold_remaining: CacheAligned<AtomicUsize>,
    /// Short metadata-only TTAS spinlock serializing controller transitions.
    /// Never held across provisioning callbacks or ring `Drop` (`Dealloc`).
    transition_lock: CacheAligned<AtomicBool>,
    /// Set under `TransitionGuard` when a concurrent caller hits
    /// `AlreadyProvisioning` while a ring is being provisioned; cleared on
    /// finish or abort so `ProvisionGuard::drop` wakes a parked waiter on
    /// transient failure/panic without livelocking on permanent OOM.
    provisioning_contention: AtomicBool,
    counters: Arc<ControllerCounters>,
}

/// Ensures a `Provisioning` slot reverts to `Empty` if the caller-supplied
/// provisioning callback panics or returns `Err`.
struct ProvisionGuard<'a, R: ElasticRing, F: FnOnce()> {
    controller: &'a RingController<R>,
    slot_idx: usize,
    armed: bool,
    on_abort: Option<F>,
}

impl<'a, R: ElasticRing, F: FnOnce()> ProvisionGuard<'a, R, F> {
    fn new(controller: &'a RingController<R>, slot_idx: usize, on_abort: F) -> Self {
        Self {
            controller,
            slot_idx,
            armed: true,
            on_abort: Some(on_abort),
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<R: ElasticRing, F: FnOnce()> Drop for ProvisionGuard<'_, R, F> {
    fn drop(&mut self) {
        if self.armed {
            let had_contention = {
                let guard = TransitionGuard::acquire(&self.controller.transition_lock.0);
                self.controller.slots[self.slot_idx].abort_provisioning(&guard);
                self.controller
                    .provisioning_contention
                    .swap(false, Ordering::Relaxed)
            };
            if had_contention && let Some(on_abort) = self.on_abort.take() {
                #[cfg(feature = "async-alloc")]
                crate::async_alloc::wake_containing_secondary_panic(on_abort);
                #[cfg(not(feature = "async-alloc"))]
                on_abort();
            }
        }
    }
}

impl<R: ElasticRing> RingController<R> {
    /// Create a controller with permanent base ring `0` and pre-validated
    /// capacities for `0..max_rings`.
    ///
    /// `base_ring_builder` receives slot `0`'s [`RingLiveCounter`] so the base
    /// ring updates the exact counter the controller reads.
    #[cfg(any(test, not(feature = "async-alloc")))]
    pub(crate) fn new(
        capacities: Box<[usize]>,
        policy: ElasticPolicy,
        base_ring_builder: impl FnOnce(RingLiveCounter) -> R,
    ) -> Self {
        Self::new_inner(
            capacities,
            policy,
            #[cfg(feature = "async-alloc")]
            None,
            base_ring_builder,
        )
    }

    #[cfg(feature = "async-alloc")]
    pub(crate) fn new_with_teardown_wake(
        capacities: Box<[usize]>,
        policy: ElasticPolicy,
        teardown_wake: Option<TeardownWake>,
        base_ring_builder: impl FnOnce(RingLiveCounter) -> R,
    ) -> Self {
        Self::new_inner(capacities, policy, teardown_wake, base_ring_builder)
    }

    fn new_inner(
        capacities: Box<[usize]>,
        policy: ElasticPolicy,
        #[cfg(feature = "async-alloc")] teardown_wake: Option<TeardownWake>,
        base_ring_builder: impl FnOnce(RingLiveCounter) -> R,
    ) -> Self {
        debug_assert!(!capacities.is_empty(), "max_rings must be at least 1");
        debug_assert_eq!(policy.validate(), Ok(()), "elastic policy must be valid");

        let max_rings = capacities.len();
        let mut prefix_cap = Vec::with_capacity(max_rings);
        let mut sum: usize = 0;
        for &cap in capacities.iter() {
            debug_assert!(
                sum.checked_add(cap).is_some(),
                "pre-validated ring capacities must not overflow usize"
            );
            sum = sum.saturating_add(cap);
            prefix_cap.push(sum);
        }

        let counters = Arc::new(ControllerCounters::new(
            max_rings,
            capacities[0],
            policy.get_expand_backoff_ops(),
            #[cfg(feature = "async-alloc")]
            teardown_wake,
        ));

        let mut slot_live = Vec::with_capacity(max_rings);
        for _ in 0..max_rings {
            slot_live.push(RingLiveCounter::new());
        }

        let base_ring = base_ring_builder(slot_live[0].clone());
        debug_assert_eq!(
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
            high_water_slot: CacheAligned(AtomicUsize::new(0)),
            cursor: CacheAligned(AtomicUsize::new(0)),
            hold_remaining: CacheAligned(AtomicUsize::new(0)),
            transition_lock: CacheAligned(AtomicBool::new(false)),
            provisioning_contention: AtomicBool::new(false),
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
        self.counters.alloc_top.0.load(Ordering::Acquire)
    }

    /// Current lifecycle state of `slot_idx`.
    #[cfg(test)]
    pub(crate) fn slot_state(&self, slot_idx: usize) -> RingState {
        self.slots[slot_idx].state()
    }

    /// Sum of live units across all rings that can hold live allocations
    /// (`Allocating` and `Quiescing`), bounded so unopened or already-dropped
    /// rings are not scanned on the hot path.
    #[inline]
    pub(crate) fn total_live(&self) -> usize {
        // Load `alloc_top` (Acquire) BEFORE `quiescing_rings` (Acquire):
        // `try_quiesce_top_once` sets `quiescing_bits[k]` (Release) and
        // increments `quiescing_rings` (Release) BEFORE decrementing
        // `alloc_top` (Release), so any reader racing with a quiesce observes
        // the draining ring in either `0..=top` or `quiescing_bits`. A
        // lock-free reader racing with a concurrent `Quiescing -> Allocating`
        // reopen may momentarily miss the reopened ring (worst case: one
        // skipped preemptive expansion or slightly stale metrics); under
        // `TransitionGuard` (used by `try_quiesce_top_once`), reopens are
        // serialized so `total_live()` is exact.
        let top = self.counters.alloc_top.0.load(Ordering::Acquire);
        let mut sum = 0usize;
        for slot in &self.slot_live[..=top] {
            sum = sum.saturating_add(slot.load());
        }
        if self.counters.quiescing_rings.load(Ordering::Acquire) > 0 {
            let start_idx = top + 1;
            let start_word = start_idx / BITS_PER_WORD;
            let max_word = self.high_water_slot.0.load(Ordering::Acquire) / BITS_PER_WORD;
            if start_word <= max_word && max_word < self.counters.quiescing_bits.len() {
                for (w_offset, word_atomic) in self.counters.quiescing_bits[start_word..=max_word]
                    .iter()
                    .enumerate()
                {
                    let word_idx = start_word + w_offset;
                    let mut word = word_atomic.load(Ordering::Acquire);
                    if w_offset == 0 {
                        // Mask out bits <= top so active rings are never double-counted.
                        let shift = start_idx % BITS_PER_WORD;
                        if shift > 0 {
                            word &= !((1usize << shift) - 1);
                        }
                    }
                    while word != 0 {
                        let bit = word.trailing_zeros() as usize;
                        let idx = word_idx * BITS_PER_WORD + bit;
                        if idx < self.slot_live.len() {
                            sum = sum.saturating_add(self.slot_live[idx].load());
                        }
                        word &= word - 1;
                    }
                }
            }
        }
        sum
    }

    /// Record one allocation attempt against the post-drop expansion backoff
    /// window, returning `true` if this allocation was still inside backoff.
    ///
    /// With `expand_backoff_ops(N)`, exactly `N` allocation attempts observe
    /// `true` after a ring drop, matching `min_ring_hold_ops(N)`. Performs a
    /// pure read-only relaxed load when no backoff is active.
    #[inline]
    pub(crate) fn note_alloc_attempt(&self) -> bool {
        let _ = saturating_dec(&self.counters.provision_backoff_remaining.0);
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
        let mut reprobed = false;
        loop {
            let top = self.counters.alloc_top.0.load(Ordering::Acquire);
            if top == 0 {
                if let Some(entrant) = self.slots[0].enter()
                    && let Some(Some(val)) = entrant.with_ring(&mut f)
                {
                    return Ok(val);
                }
                return Err(0);
            }

            let count = top + 1;
            let start = match self.policy.get_placement() {
                PlacementPolicy::RoundRobin => {
                    self.cursor.0.fetch_add(1, Ordering::Relaxed) % count
                }
                PlacementPolicy::FirstFit => 0,
            };
            let mut saw_transition = false;
            for offset in 0..count {
                let idx = (start + offset) % count;
                if let Some(entrant) = self.slots[idx].enter() {
                    if let Some(Some(val)) = entrant.with_ring(&mut f) {
                        return Ok(val);
                    }
                } else {
                    // Concurrent contraction transitioned `idx` out of
                    // `Allocating` mid-scan; re-probe once so a 3-thread
                    // quiesce-then-reopen ABA cannot falsely report `ArenaFull`.
                    saw_transition = true;
                }
            }
            if saw_transition && !reprobed {
                reprobed = true;
                continue;
            }
            return Err(top);
        }
    }

    /// Evaluate whether expansion is needed and, if so, either re-open
    /// `alloc_top + 1` via `Weak::upgrade()` or provision a new ring
    /// single-flight outside `TransitionGuard`.
    #[cfg(test)]
    pub(crate) fn try_expand<E>(
        &self,
        reason: ExpandReason,
        provision: impl FnOnce(usize, RingLiveCounter) -> Result<R, E>,
    ) -> ExpandOutcome<E> {
        self.try_expand_with_abort(reason, provision, || {})
    }

    #[inline]
    fn is_provision_backed_off(&self, reason: ExpandReason) -> bool {
        self.counters
            .provision_backoff_remaining
            .0
            .load(Ordering::Relaxed)
            > 0
            && !(matches!(reason, ExpandReason::FullAt { .. }) && self.total_live() == 0)
    }

    /// Same as `try_expand`, invoking `on_abort` outside `TransitionGuard` if
    /// provisioning fails or unwinds AND at least one concurrent caller
    /// observed `AlreadyProvisioning` during this provisioning attempt.
    pub(crate) fn try_expand_with_abort<E>(
        &self,
        reason: ExpandReason,
        provision: impl FnOnce(usize, RingLiveCounter) -> Result<R, E>,
        on_abort: impl FnOnce(),
    ) -> ExpandOutcome<E> {
        // Lock-free fast pre-check before touching `transition_lock`.
        let top = self.counters.alloc_top.0.load(Ordering::Acquire);
        let fast_target = match self.check_expand_needed(top, reason) {
            ExpandOutcome::Expanded(target) => target,
            other => return other,
        };
        // Lock-free provider-failure backoff: if the previous provisioning
        // attempt failed, suppress repeated provider calls on an `Empty` slot
        // while `provision_backoff_remaining > 0` (counted down on every
        // `note_alloc_attempt`), EXCEPT on a `FullAt` request against an empty
        // arena (`total_live() == 0`) so a parked higher-order waiter or sync
        // caller after a transient failure recovers immediately once active
        // rings drain. O(1) reopen of a `Quiescing` ring is never suppressed.
        if self.slots[fast_target].state() == RingState::Empty
            && self.is_provision_backed_off(reason)
        {
            return ExpandOutcome::NotNeeded;
        }
        // Preemptive (`Threshold`) expansions do not park an async waiter and
        // therefore do not need to arm `provisioning_contention` under
        // `TransitionGuard`. Skip the spinlock completely when `fast_target`
        // is already `Provisioning`. (`Quiescing` still enters the lock to
        // attempt O(1) `Weak::upgrade()` reopen.)
        if matches!(reason, ExpandReason::Threshold { .. })
            && self.slots[fast_target].state() == RingState::Provisioning
        {
            return ExpandOutcome::AlreadyProvisioning;
        }

        // Metadata-only critical section to claim `target = top + 1`.
        let target = {
            let guard = TransitionGuard::acquire(&self.transition_lock.0);
            let top = self.counters.alloc_top.0.load(Ordering::Acquire);
            match self.check_expand_needed(top, reason) {
                ExpandOutcome::Expanded(_) => {}
                other => return other,
            }

            let target = top + 1;
            match self.slots[target].state() {
                RingState::Provisioning => {
                    self.provisioning_contention.store(true, Ordering::Relaxed);
                    return ExpandOutcome::AlreadyProvisioning;
                }
                RingState::Quiescing => {
                    match self.slots[target].reopen_or_begin_provisioning(&guard, || {
                        if self.counters.slot_teardown_done[target].load(Ordering::Acquire) {
                            return true;
                        }
                        // Publish contention before re-checking with SeqCst so
                        // `RingDropHook::drop` cannot complete silently without
                        // waking a parked async waiter.
                        self.counters
                            .teardown_contention
                            .store(true, Ordering::SeqCst);
                        self.counters.slot_teardown_done[target].load(Ordering::SeqCst)
                    }) {
                        ReopenOutcome::Reopened(arc) => {
                            arc.drop_hook.quiesced.store(false, Ordering::Release);
                            self.counters.reopens.fetch_add(1, Ordering::Relaxed);
                            self.hold_remaining
                                .0
                                .store(self.policy.get_min_ring_hold_ops(), Ordering::Relaxed);
                            // Advance `alloc_top` before decrementing draining
                            // counters; `live_capacity` is invariant across
                            // reopen because the backing stayed allocated.
                            self.counters.alloc_top.0.store(target, Ordering::Release);
                            self.counters.clear_quiescing_bit(target);
                            self.counters
                                .quiescing_rings
                                .fetch_sub(1, Ordering::Release);
                            self.counters
                                .draining_capacity
                                .fetch_sub(arc.capacity(), Ordering::Relaxed);
                            return ExpandOutcome::Reopened(target);
                        }
                        ReopenOutcome::BeginProvisioning => {
                            if self.is_provision_backed_off(reason) {
                                self.slots[target].abort_provisioning(&guard);
                                return ExpandOutcome::NotNeeded;
                            }
                            self.provisioning_contention.store(false, Ordering::Relaxed);
                            target
                        }
                        ReopenOutcome::Deallocating => return ExpandOutcome::Draining,
                    }
                }
                RingState::Empty => {
                    // Recheck provider backoff under `TransitionGuard` so a
                    // concurrent caller that passed the lock-free pre-check
                    // before another caller failed cannot bypass backoff.
                    if self.is_provision_backed_off(reason) {
                        return ExpandOutcome::NotNeeded;
                    }
                    self.slots[target].begin_provisioning_from_empty(&guard);
                    self.provisioning_contention.store(false, Ordering::Relaxed);
                    target
                }
                RingState::Allocating => {
                    debug_assert!(
                        false,
                        "slot alloc_top + 1 cannot be Allocating under TransitionGuard"
                    );
                    return ExpandOutcome::AlreadyExpanded;
                }
            }
        };

        // Run the caller provisioning callback OUTSIDE `TransitionGuard`.
        // `ProvisionGuard` reverts the slot to `Empty` (and runs `on_abort` if
        // another caller hit `AlreadyProvisioning`) if `provision` panics or
        // returns `Err`.
        let mut provision_guard = ProvisionGuard::new(self, target, on_abort);
        let ring = match provision(target, self.slot_live[target].clone()) {
            Ok(ring) => ring,
            Err(err) => {
                self.counters.on_provision_failed();
                return ExpandOutcome::ProvisionFailed(err);
            }
        };
        debug_assert_eq!(
            ring.capacity(),
            self.capacities[target],
            "provisioned ring capacity must match pre-validated geometry"
        );
        let managed = ManagedRing::new(
            ring,
            target,
            self.capacities[target],
            Arc::clone(&self.counters),
        );
        let Ok(managed) = RingArc::try_new(managed) else {
            // `managed` drops here, running `R::drop` (`Dealloc::dealloc`) and
            // resetting `slot_teardown_done[target] = true`. `provision_guard`
            // reverts `slots[target]` to `Empty` on return.
            self.counters.on_provision_failed();
            return ExpandOutcome::OutOfMemory;
        };

        {
            let guard = TransitionGuard::acquire(&self.transition_lock.0);
            provision_guard.disarm();
            self.provisioning_contention.store(false, Ordering::Relaxed);
            // `quiesce()` refuses to quiesce `alloc_top` while `alloc_top + 1`
            // is `Provisioning`, so `target == alloc_top + 1` is invariant.
            debug_assert_eq!(
                self.counters.alloc_top.0.load(Ordering::Acquire) + 1,
                target
            );
            self.slots[target].finish_provisioning(managed, &guard);
            self.counters
                .live_capacity
                .fetch_add(self.capacities[target], Ordering::Relaxed);
            self.counters.expansions.fetch_add(1, Ordering::Relaxed);
            self.hold_remaining
                .0
                .store(self.policy.get_min_ring_hold_ops(), Ordering::Relaxed);
            self.high_water_slot.0.fetch_max(target, Ordering::Release);
            self.counters.alloc_top.0.store(target, Ordering::Release);
        }

        ExpandOutcome::Expanded(target)
    }

    /// Evaluate whether `reason` permits expanding above `top`. Returns
    /// `ExpandOutcome::Expanded(top + 1)` as a proceed sentinel when expansion
    /// should continue.
    #[inline]
    fn check_expand_needed<E>(&self, top: usize, reason: ExpandReason) -> ExpandOutcome<E> {
        if let ExpandReason::FullAt { observed_top } = reason
            && top != observed_top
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
        let top = self.counters.alloc_top.0.load(Ordering::Acquire);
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
        let k = self.counters.alloc_top.0.load(Ordering::Acquire);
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
        self.counters.set_quiescing_bit(k);
        self.counters
            .quiescing_rings
            .fetch_add(1, Ordering::Release);
        self.counters
            .draining_capacity
            .fetch_add(cap, Ordering::Relaxed);
        self.counters.quiesces.fetch_add(1, Ordering::Relaxed);

        // Remove `k` from the active prefix first so new probes stop targeting
        // it, then quiesce slot `k` (waiting for any active entrants to exit).
        self.counters.alloc_top.0.store(k - 1, Ordering::Release);
        let arc = self.slots[k].quiesce(&guard)?;
        arc.drop_hook.quiesced.store(true, Ordering::Release);
        Some((k, arc))
    }

    /// Fold over all currently `Allocating` rings `0..=alloc_top` lock-free
    /// using per-slot [`SlotEntrant`](crate::elastic::slot::SlotEntrant)
    /// guards, skipping any slot that concurrently transitions out of
    /// `Allocating`.
    pub(crate) fn fold_active<T: Copy>(
        &self,
        mut acc: T,
        mut f: impl FnMut(T, &RingArc<ManagedRing<R>>) -> T,
    ) -> T {
        let top = self.counters.alloc_top.0.load(Ordering::Acquire);
        for idx in 0..=top {
            if let Some(entrant) = self.slots[idx].enter()
                && let Some(next) = entrant.with_ring(|ring| f(acc, ring))
            {
                acc = next;
            }
        }
        acc
    }

    /// Snapshot current ring-level metrics.
    pub(crate) fn metrics(&self) -> ElasticRingMetrics {
        let top = self.counters.alloc_top.0.load(Ordering::Acquire);
        let active_rings = top + 1;
        let active_capacity = self.prefix_cap[top];
        let quiescing_rings = self.counters.quiescing_rings.load(Ordering::Relaxed);
        let draining_capacity = self.counters.draining_capacity.load(Ordering::Relaxed);
        let live_capacity = self.counters.live_capacity.load(Ordering::Relaxed);

        ElasticRingMetrics {
            active_rings,
            quiescing_rings,
            max_rings: self.max_rings(),
            active_capacity,
            draining_capacity,
            live_capacity,
            expansions: self.counters.expansions.load(Ordering::Relaxed) as u64,
            reopens: self.counters.reopens.load(Ordering::Relaxed) as u64,
            quiesces: self.counters.quiesces.load(Ordering::Relaxed) as u64,
            drops: self.counters.drops.load(Ordering::Relaxed) as u64,
            provision_failures: self.counters.provision_failures.load(Ordering::Relaxed) as u64,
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
