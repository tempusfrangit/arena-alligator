//! Elastic fixed-slot arena (`ElasticFixedArena`), builder, metrics, and
//! hazmat raw wrapper.

use core::alloc::Layout;
use core::fmt;
use core::marker::PhantomData;
use core::mem::ManuallyDrop;
use core::num::NonZeroUsize;

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::allocation::Allocation;
use crate::arena::{ArenaInner, AutoSpill, BuildConfig, InitPolicy, PageSize, Standard, align_up};
use crate::buffer::Buffer;
use crate::dealloc::Dealloc;
use crate::elastic::controller::{
    ElasticRing, ElasticRingMetrics, ExpandOutcome, ExpandReason, ManagedRing, RingController,
    RingLiveCounter,
};
use crate::elastic::policy::ElasticPolicy;
use crate::elastic::provider::{ErasedProvider, ErasedRingRegion, RingRegion, RingSpec};
use crate::error::{AllocError, BuildError};
use crate::sync::Arc;
use crate::sync::atomic::{AtomicUsize, Ordering};
use crate::sync::ring_ref::{self, RingArc, RingWeak};

#[cfg(feature = "hazmat-raw-access")]
use crate::arena::HazmatRaw;

/// Default expansion coefficient (`1.0`: every ring has identical slot count).
pub const DEFAULT_EXPANSION_COEFFICIENT: f64 = 1.0;

/// Aggregate lifetime counters across all rings (including dropped rings) of
/// one [`ElasticFixedArena`].
struct ElasticFixedAggMetrics {
    allocations_ok: AtomicUsize,
    allocations_failed: AtomicUsize,
    frees: AtomicUsize,
    frozen: AtomicUsize,
    spills: AtomicUsize,
}

impl ElasticFixedAggMetrics {
    fn new() -> Self {
        Self {
            allocations_ok: AtomicUsize::new(0),
            allocations_failed: AtomicUsize::new(0),
            frees: AtomicUsize::new(0),
            frozen: AtomicUsize::new(0),
            spills: AtomicUsize::new(0),
        }
    }
}

/// Snapshot of [`ElasticFixedArena`] metrics, combining ring-level lifecycle
/// counters with aggregate fixed-slot allocation counters across all rings
/// (including rings that have already drained and dropped).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ElasticFixedMetrics {
    /// Count of rings currently in `Allocating` (`alloc_top + 1`).
    pub active_rings: usize,
    /// Count of rings currently in `Quiescing` and not yet dropped.
    pub quiescing_rings: usize,
    /// Configured ring ceiling (`max_rings`).
    pub max_rings: usize,
    /// Total capacity of `Allocating` rings in bytes.
    pub active_capacity: usize,
    /// Total capacity of `Quiescing` rings still draining in bytes.
    pub draining_capacity: usize,
    /// Total backing capacity currently allocated across `Allocating` and
    /// `Quiescing` rings in bytes.
    ///
    /// Sampled from an independent atomic counter so it stays stable across
    /// `Quiescing -> Allocating` re-opens; during a concurrent ring transition,
    /// this value may transiently differ from `active_capacity + draining_capacity`.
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
    /// Cumulative successful arena-backed allocations across all rings.
    pub allocations_ok: u64,
    /// Cumulative failed allocation attempts (`ArenaFull`).
    pub allocations_failed: u64,
    /// Cumulative slot releases across all rings.
    pub frees: u64,
    /// Cumulative arena-backed freezes across all rings.
    pub frozen: u64,
    /// Cumulative spill transitions from arena-backed to heap-backed storage.
    pub spills: u64,
    /// Currently retained arena-backed capacity across all rings in bytes.
    pub bytes_live: usize,
}

/// One fixed-slot backing ring managed by [`RingController`].
pub(crate) struct FixedRing {
    pub(crate) inner: ArenaInner,
    live: RingLiveCounter,
    agg: Arc<ElasticFixedAggMetrics>,
    controller: RingWeak<RingController<FixedRing>>,
}

impl ElasticRing for FixedRing {
    #[inline]
    fn capacity(&self) -> usize {
        self.inner.slot_count
    }
}

impl FixedRing {
    #[inline]
    pub(crate) fn record_slot_freed(&self) {
        self.live.sub(1);
        self.agg.frees.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_frozen(&self) {
        self.agg.frozen.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_spill(&self) {
        self.agg.spills.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn maybe_quiesce(&self) {
        if let Some(controller) = self.controller.upgrade() {
            let _ = controller.maybe_quiesce();
        }
    }
}

/// Pre-validated immutable configuration shared across clones of an
/// [`ElasticFixedArena`].
struct ElasticFixedConfig {
    slot_capacity: usize,
    alignment: usize,
    auto_spill: bool,
    init_policy: InitPolicy,
    page_size: Option<usize>,
    ring_slots: Box<[usize]>,
    provider: Option<ErasedProvider>,
    #[cfg(feature = "async-alloc")]
    wake_handle: Option<crate::async_alloc::WakeHandle>,
}

impl ElasticFixedConfig {
    fn spec_for(&self, ring_index: usize) -> RingSpec {
        let slot_count = self.ring_slots[ring_index];
        RingSpec {
            ring_index,
            slot_count,
            slot_capacity: self.slot_capacity,
            total_size: slot_count * self.slot_capacity,
            alignment: self.alignment,
        }
    }

    fn build_arena_inner(&self, ring_index: usize) -> Result<ArenaInner, BuildError> {
        let spec = self.spec_for(ring_index);
        match &self.provider {
            None => ArenaInner::new_heap_fallible(
                spec.slot_count,
                spec.slot_capacity,
                spec.alignment,
                self.auto_spill,
                self.init_policy,
                self.page_size,
                #[cfg(feature = "async-alloc")]
                self.wake_handle.clone(),
            ),
            Some(provider) => {
                let region: ErasedRingRegion = provider(spec)?;
                let ptr = region.ptr.as_ptr();
                if (ptr as usize) & (spec.alignment - 1) != 0 {
                    // SAFETY: Provider transferred ownership of `ptr..ptr+len`
                    // to `RingRegion`; drop metadata before releasing backing.
                    unsafe { region.release() };
                    return Err(BuildError::InvalidAlignment);
                }
                if region.len < spec.total_size {
                    // SAFETY: Same ownership release as alignment rejection.
                    unsafe { region.release() };
                    return Err(BuildError::SlotSizeExceedsBacking);
                }
                // SAFETY: Caller of `with_provider` upheld `from_raw` safety
                // invariants, and alignment + minimum length were verified above.
                unsafe {
                    ArenaInner::new_raw_erased(
                        ptr,
                        region.len,
                        spec.slot_count,
                        spec.slot_capacity,
                        self.auto_spill,
                        self.init_policy,
                        region.dealloc,
                        region.meta,
                        #[cfg(feature = "async-alloc")]
                        self.wake_handle.clone(),
                    )
                }
            }
        }
    }

    fn provision_ring(
        &self,
        ring_index: usize,
        live: RingLiveCounter,
        agg: Arc<ElasticFixedAggMetrics>,
        controller: RingWeak<RingController<FixedRing>>,
    ) -> Result<FixedRing, BuildError> {
        let inner = self.build_arena_inner(ring_index)?;
        Ok(FixedRing {
            inner,
            live,
            agg,
            controller,
        })
    }
}

struct ElasticFixedInner {
    controller: RingArc<RingController<FixedRing>>,
    config: ElasticFixedConfig,
    agg: Arc<ElasticFixedAggMetrics>,
    #[cfg(feature = "async-alloc")]
    waiting: Arc<AtomicUsize>,
}

/// Elastic fixed-slot arena allocator supporting dynamic ring expansion and
/// contraction.
///
/// Manages up to `max_rings` fixed-slot backing rings (`0..max_rings`). Ring
/// `0` is permanently open. Higher rings open on demand as utilization crosses
/// [`ElasticPolicy`]'s expansion threshold (or when open rings fill), quiesce
/// when working-set utilization drops below the quiesce threshold, re-open in
/// O(1) via `Weak::upgrade()` if demand spikes again while draining, and drop
/// their backing memory automatically via RAII once their last live
/// [`Buffer`], `RawRegion`, or [`Bytes`](bytes::Bytes) is released.
///
/// Cheap to clone; clones share the same controller and backing rings.
#[derive(Clone)]
pub struct ElasticFixedArena {
    inner: Arc<ElasticFixedInner>,
}

impl fmt::Debug for ElasticFixedArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ElasticFixedArena")
            .field("slot_capacity", &self.inner.config.slot_capacity)
            .field("max_rings", &self.inner.controller.max_rings())
            .field("active_rings", &(self.inner.controller.alloc_top() + 1))
            .finish()
    }
}

/// RAII rollback guard for a claimed fixed slot across post-claim work
/// (`zero_if_cold`, `maybe_preemptive_expand`).
///
/// Publishes the slot back to the bitmap on unwind and notifies waiters while
/// containing any secondary custom-waiter panic so unwinding cannot abort.
struct ClaimedSlotGuard {
    managed: ManuallyDrop<RingArc<ManagedRing<FixedRing>>>,
    slot_idx: usize,
}

impl ClaimedSlotGuard {
    fn new(managed: RingArc<ManagedRing<FixedRing>>, slot_idx: usize) -> Self {
        Self {
            managed: ManuallyDrop::new(managed),
            slot_idx,
        }
    }

    fn into_managed(self) -> RingArc<ManagedRing<FixedRing>> {
        let mut this = ManuallyDrop::new(self);
        // SAFETY: `this` is wrapped in `ManuallyDrop`, so `Drop` will not run
        // and `managed` is moved out exactly once.
        unsafe { ManuallyDrop::take(&mut this.managed) }
    }
}

impl Drop for ClaimedSlotGuard {
    fn drop(&mut self) {
        // SAFETY: `into_managed` suppresses `Drop`, so `managed` is valid here.
        let managed = unsafe { ManuallyDrop::take(&mut self.managed) };
        let ring = managed.ring();
        if ring.inner.init_policy == InitPolicy::Zero {
            let offset = self.slot_idx * ring.inner.slot_capacity;
            // SAFETY: this guard exclusively owns `self.slot_idx`.
            unsafe {
                crate::arena::zeroize_region(ring.inner.ptr.add(offset), ring.inner.slot_capacity);
            }
            if let Some(ref zeroed_bm) = ring.inner.zeroed_bitmap {
                zeroed_bm.set_range(self.slot_idx, self.slot_idx + 1);
            }
        }
        ring.record_slot_freed();
        ring.inner.bitmap.free(self.slot_idx);
        // Deliver wake AFTER publishing the slot back to the bitmap so a
        // parked waiter that missed an earlier `ProvisionGuard` abort wake
        // cannot strand, while containing any secondary custom-waiter panic so
        // unwinding cannot double-panic abort.
        #[cfg(feature = "async-alloc")]
        if let Some(wake_handle) = &ring.inner.wake_handle {
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                wake_handle.wake();
            }));
        }
        if managed.has_quiesce_candidate() {
            ring.maybe_quiesce();
        }
    }
}

impl ElasticFixedArena {
    /// Create a builder for an elastic fixed-slot arena.
    ///
    /// - `base_slots`: number of slots in permanent base ring `0` (and each
    ///   subsequent ring when `expansion_coefficient == 1.0`).
    /// - `slot_capacity`: per-slot capacity in bytes (rounded up to alignment).
    /// - `max_rings`: hard ceiling on total backing rings (`>= 1`).
    pub fn with_slot_capacity(
        base_slots: NonZeroUsize,
        slot_capacity: NonZeroUsize,
        max_rings: NonZeroUsize,
    ) -> ElasticFixedArenaBuilder {
        ElasticFixedArenaBuilder {
            base_slots,
            slot_capacity,
            max_rings,
            expansion_coefficient: DEFAULT_EXPANSION_COEFFICIENT,
            policy: ElasticPolicy::default(),
            config: BuildConfig::new(),
            provider: None,
            _mode: PhantomData,
        }
    }

    /// Capacity of each slot in bytes (aligned).
    pub fn slot_capacity(&self) -> usize {
        self.inner.config.slot_capacity
    }

    /// Configured ring ceiling (`max_rings`).
    pub fn max_rings(&self) -> usize {
        self.inner.controller.max_rings()
    }

    /// Snapshot current elastic and aggregate fixed-slot metrics.
    pub fn metrics(&self) -> ElasticFixedMetrics {
        let rm: ElasticRingMetrics = self.inner.controller.metrics();
        let sc = self.inner.config.slot_capacity;
        let total_live_slots = self.inner.controller.total_live();
        ElasticFixedMetrics {
            active_rings: rm.active_rings,
            quiescing_rings: rm.quiescing_rings,
            max_rings: rm.max_rings,
            active_capacity: rm.active_capacity.saturating_mul(sc),
            draining_capacity: rm.draining_capacity.saturating_mul(sc),
            live_capacity: rm.live_capacity.saturating_mul(sc),
            expansions: rm.expansions,
            reopens: rm.reopens,
            quiesces: rm.quiesces,
            drops: rm.drops,
            provision_failures: rm.provision_failures,
            allocations_ok: self.inner.agg.allocations_ok.load(Ordering::Relaxed) as u64,
            allocations_failed: self.inner.agg.allocations_failed.load(Ordering::Relaxed) as u64,
            frees: self.inner.agg.frees.load(Ordering::Relaxed) as u64,
            frozen: self.inner.agg.frozen.load(Ordering::Relaxed) as u64,
            spills: self.inner.agg.spills.load(Ordering::Relaxed) as u64,
            bytes_live: total_live_slots.saturating_mul(sc),
        }
    }

    /// Allocate a [`Buffer`] from an active ring, expanding dynamically up to
    /// `max_rings` if utilization crosses the configured threshold or all open
    /// rings are full.
    ///
    /// Returns `Err(AllocError::ArenaFull)` if all `max_rings` rings are open
    /// and exhausted, if provisioning a new ring fails, or if all currently
    /// open rings are full while another thread is concurrently provisioning
    /// the next ring.
    pub fn allocate(&self) -> Result<Buffer, AllocError> {
        let (managed, slot_idx, in_backoff) = self.claim_slot()?;
        let (ptr, auto_spill, offset, slot_capacity) = {
            let ring = managed.ring();
            let inner = &ring.inner;
            let offset = slot_idx * inner.slot_capacity;
            (inner.ptr, inner.auto_spill, offset, inner.slot_capacity)
        };

        let guard = ClaimedSlotGuard::new(managed, slot_idx);
        // Cold `InitPolicy::Zero` scrubbing runs AFTER `SlotEntrant` was
        // dropped inside `claim_slot()`, so `quiesce()` never spins across
        // zeroization.
        // SAFETY: `slot_idx` was exclusively claimed from `inner.bitmap`.
        unsafe { guard.managed.ring().inner.zero_if_cold(slot_idx) };

        self.maybe_preemptive_expand(in_backoff);
        Ok(Buffer::new(
            Allocation::ElasticFixed {
                ring: guard.into_managed(),
                slot_idx,
            },
            ptr,
            auto_spill,
            offset,
            slot_capacity,
        ))
    }

    /// Run a preemptive threshold expansion check after an allocation succeeds.
    /// Provisioning failure is intentionally ignored because the caller already
    /// holds a valid allocation.
    fn maybe_preemptive_expand(&self, in_backoff: bool) {
        let outcome = self.inner.controller.try_expand_with_abort(
            ExpandReason::Threshold { in_backoff },
            |idx: usize, live: RingLiveCounter| {
                let weak = ring_ref::downgrade(&self.inner.controller);
                self.inner
                    .config
                    .provision_ring(idx, live, Arc::clone(&self.inner.agg), weak)
            },
            || {
                #[cfg(feature = "async-alloc")]
                self.wake_on_provision_abort();
            },
        );
        #[cfg(feature = "async-alloc")]
        if let ExpandOutcome::Expanded(ring_idx) | ExpandOutcome::Reopened(ring_idx) = outcome {
            self.wake_for_expand(ring_idx);
        }
        #[cfg(not(feature = "async-alloc"))]
        let _ = outcome;
    }

    #[cfg(feature = "async-alloc")]
    pub(crate) fn waiting(&self) -> &AtomicUsize {
        &self.inner.waiting
    }

    /// Wake parked async waiters after a ring expansion or reopen publishes new
    /// capacity.
    #[cfg(feature = "async-alloc")]
    fn wake_for_expand(&self, ring_idx: usize) {
        let Some(wake_handle) = &self.inner.config.wake_handle else {
            return;
        };
        // `alloc_top.store(ring_idx, Release)` is Release, not SeqCst; pair a
        // SeqCst fence with the waiter's SeqCst fence before loading `waiting`.
        crate::sync::atomic::fence(Ordering::SeqCst);
        let waiting = self.inner.waiting.load(Ordering::SeqCst);
        if waiting == 0 {
            return;
        }
        let wakes = waiting.min(self.inner.config.ring_slots[ring_idx]);
        for _ in 0..wakes {
            wake_handle.wake();
        }
    }

    /// Wake one parked async waiter when a contending provisioning attempt
    /// aborts (`Err` or panic) so a waiter that parked solely on
    /// `AlreadyProvisioning` can retry once the slot reverts to `Empty`.
    #[cfg(feature = "async-alloc")]
    fn wake_on_provision_abort(&self) {
        let Some(wake_handle) = &self.inner.config.wake_handle else {
            return;
        };
        // `abort_provisioning` stores `STATE_EMPTY` with Release; pair a SeqCst
        // fence with the waiter's SeqCst fence before loading `waiting`.
        crate::sync::atomic::fence(Ordering::SeqCst);
        if self.inner.waiting.load(Ordering::SeqCst) > 0 {
            wake_handle.wake();
        }
    }

    /// Claim one slot from an active ring (expanding on `FullAt` if needed),
    /// returning `(managed, slot_idx, in_backoff)` after dropping
    /// `SlotEntrant`.
    fn claim_slot(&self) -> Result<(RingArc<ManagedRing<FixedRing>>, usize, bool), AllocError> {
        let in_backoff = self.inner.controller.note_alloc_attempt();

        let provision = |idx: usize, live: RingLiveCounter| {
            let weak = ring_ref::downgrade(&self.inner.controller);
            self.inner
                .config
                .provision_ring(idx, live, Arc::clone(&self.inner.agg), weak)
        };

        let mut retries = self.inner.controller.max_rings();
        loop {
            match self.inner.controller.probe_alloc(|managed| {
                let ring = managed.ring();
                let slot_idx = ring.inner.bitmap.try_alloc()?;
                ring.live.add(1);
                self.inner
                    .agg
                    .allocations_ok
                    .fetch_add(1, Ordering::Relaxed);
                Some((managed.clone(), slot_idx))
            }) {
                Ok((managed, slot_idx)) => return Ok((managed, slot_idx, in_backoff)),
                Err(observed_top) => {
                    if retries == 0 {
                        self.inner
                            .agg
                            .allocations_failed
                            .fetch_add(1, Ordering::Relaxed);
                        return Err(AllocError::ArenaFull);
                    }
                    retries -= 1;

                    match self.inner.controller.try_expand_with_abort(
                        ExpandReason::FullAt { observed_top },
                        provision,
                        || {
                            #[cfg(feature = "async-alloc")]
                            self.wake_on_provision_abort();
                        },
                    ) {
                        ExpandOutcome::Expanded(ring_idx) | ExpandOutcome::Reopened(ring_idx) => {
                            #[cfg(feature = "async-alloc")]
                            self.wake_for_expand(ring_idx);
                            #[cfg(not(feature = "async-alloc"))]
                            let _ = ring_idx;
                            continue;
                        }
                        ExpandOutcome::AlreadyExpanded => continue,
                        ExpandOutcome::AtCapacity
                        | ExpandOutcome::AlreadyProvisioning
                        | ExpandOutcome::Draining
                        | ExpandOutcome::ProvisionFailed(_)
                        | ExpandOutcome::OutOfMemory
                        | ExpandOutcome::NotNeeded => {
                            self.inner
                                .agg
                                .allocations_failed
                                .fetch_add(1, Ordering::Relaxed);
                            return Err(AllocError::ArenaFull);
                        }
                    }
                }
            }
        }
    }
}

/// Builder for [`ElasticFixedArena`].
///
/// Created via [`ElasticFixedArena::with_slot_capacity()`]. Follows the same
/// compile-time typestate modes as [`FixedArenaBuilder`](crate::FixedArenaBuilder):
/// [`Standard`], [`AutoSpill`], and `HazmatRaw` (with `hazmat-raw-access`).
pub struct ElasticFixedArenaBuilder<Mode = Standard> {
    base_slots: NonZeroUsize,
    slot_capacity: NonZeroUsize,
    max_rings: NonZeroUsize,
    expansion_coefficient: f64,
    policy: ElasticPolicy,
    config: BuildConfig,
    provider: Option<ErasedProvider>,
    _mode: PhantomData<Mode>,
}

impl<Mode> ElasticFixedArenaBuilder<Mode> {
    /// Alignment for ring backing memory, slot boundaries, and slot capacities.
    ///
    /// Must be a power of 2. Default: `1`.
    pub fn alignment(mut self, n: usize) -> Self {
        self.config.alignment = n;
        self
    }

    /// Set the initialization policy for allocated buffers (`Uninit` or `Zero`).
    pub fn init_policy(mut self, policy: InitPolicy) -> Self {
        self.config.init_policy = policy;
        self
    }

    /// Set the page size used for prefaulting self-allocated rings.
    ///
    /// Defaults to [`PageSize::Auto`], which synchronously touches every page
    /// of each newly provisioned ring inside `allocate()` (matching
    /// [`FixedArena::build()`](crate::FixedArenaBuilder::build)). Pass
    /// [`PageSize::Unknown`] to skip synchronous prefaulting during runtime
    /// expansion.
    ///
    /// Ignored when a custom provisioning callback is supplied via
    /// [`with_provider()`](Self::with_provider).
    pub fn page_size(mut self, policy: PageSize) -> Self {
        self.config.page_size = policy;
        self
    }

    /// Configure utilization thresholds, hysteresis, anti-thrash windows, and
    /// ring placement policy.
    pub fn policy(mut self, policy: ElasticPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Set the per-ring slot-count growth multiplier (`>= 1.0`, finite).
    ///
    /// Ring `i` has `ceil(slots(i - 1) * expansion_coefficient)` slots. All
    /// ring geometries `0..max_rings` are computed and validated up front at
    /// `build()` time so runtime expansion cannot overflow. Default: `1.0`.
    pub fn expansion_coefficient(mut self, coeff: f64) -> Self {
        self.expansion_coefficient = coeff;
        self
    }

    /// Supply a custom provisioning callback to allocate (and optionally
    /// prefault, NUMA-bind, or RDMA-register) each ring `0..max_rings`.
    ///
    /// Caller-provisioned rings are never prefaulted by the arena. Per-ring
    /// metadata `M` returned in [`RingRegion::meta`] is readable in O(1) via
    /// [`Buffer::ring_meta()`] (and `RawRegion::ring_meta()` with
    /// `hazmat-raw-access`) and is guaranteed to drop before [`Dealloc::dealloc`]
    /// runs.
    ///
    /// `provider` may be called multiple times for the same
    /// [`RingSpec::ring_index`] after an earlier ring at that index has
    /// quiesced and finished deallocating. [`Dealloc::dealloc`] runs on
    /// whichever thread drops the final reference keeping that ring alive.
    ///
    /// # Safety
    ///
    /// Every [`RingRegion`] returned by `provider` must satisfy the same memory
    /// ownership, exclusivity, alignment (`>= spec.alignment`), length
    /// (`>= spec.total_size`), and [`Dealloc`] lifetime invariants as
    /// [`FixedArena::from_raw`](crate::FixedArena::from_raw).
    pub unsafe fn with_provider<F, D, M, E>(mut self, provider: F) -> Self
    where
        F: Fn(RingSpec) -> Result<RingRegion<D, M>, E> + Send + Sync + 'static,
        D: Dealloc,
        M: Send + Sync + 'static,
        E: 'static,
    {
        self.provider = Some(alloc::sync::Arc::new(move |spec| {
            provider(spec)
                .map_err(|_| BuildError::ProviderFailed)
                .and_then(ErasedRingRegion::try_from_typed)
        }));
        self
    }

    fn build_elastic(
        self,
        #[cfg(feature = "async-alloc")] wake_handle: Option<crate::async_alloc::WakeHandle>,
    ) -> Result<ElasticFixedArena, BuildError> {
        self.config.validate_alignment()?;
        self.policy.validate()?;

        let aligned_capacity = align_up(self.slot_capacity.get(), self.config.alignment)
            .ok_or(BuildError::SizeOverflow)?;
        let ring_slots = prevalidate_fixed_ring_slots(
            self.base_slots.get(),
            aligned_capacity,
            self.config.alignment,
            self.max_rings.get(),
            self.expansion_coefficient,
        )?;

        let page_size = if self.provider.is_some() {
            None
        } else {
            self.config.page_size.resolve()
        };

        let config = ElasticFixedConfig {
            slot_capacity: aligned_capacity,
            alignment: self.config.alignment,
            auto_spill: self.config.auto_spill,
            init_policy: self.config.init_policy,
            page_size,
            ring_slots: ring_slots.clone(),
            provider: self.provider,
            #[cfg(feature = "async-alloc")]
            wake_handle,
        };

        let agg = Arc::new(ElasticFixedAggMetrics::new());

        // Provision base ring 0 before constructing the cyclic `RingController`
        // so any failure surfaces cleanly as `Err(BuildError)`.
        let base_inner = config.build_arena_inner(0)?;
        let agg_base = Arc::clone(&agg);
        let policy = self.policy;
        #[cfg(feature = "async-alloc")]
        let waiting = Arc::new(AtomicUsize::new(0));
        #[cfg(feature = "async-alloc")]
        let teardown_wake = config.wake_handle.as_ref().map(|wake_handle| {
            crate::elastic::controller::TeardownWake::Fixed {
                wake_handle: wake_handle.clone(),
                waiting: Arc::clone(&waiting),
            }
        });
        let controller = ring_ref::new_cyclic(|weak| {
            #[cfg(feature = "async-alloc")]
            {
                RingController::new_with_teardown_wake(ring_slots, policy, teardown_wake, |live| {
                    FixedRing {
                        inner: base_inner,
                        live,
                        agg: agg_base,
                        controller: weak.clone(),
                    }
                })
            }
            #[cfg(not(feature = "async-alloc"))]
            {
                RingController::new(ring_slots, policy, |live| FixedRing {
                    inner: base_inner,
                    live,
                    agg: agg_base,
                    controller: weak.clone(),
                })
            }
        });

        Ok(ElasticFixedArena {
            inner: Arc::new(ElasticFixedInner {
                controller,
                config,
                agg,
                #[cfg(feature = "async-alloc")]
                waiting,
            }),
        })
    }

    #[cfg(feature = "async-alloc")]
    fn build_elastic_async_parts<W: crate::async_alloc::Waiter>(
        self,
        waiters: W,
    ) -> Result<(ElasticFixedArena, alloc::sync::Arc<W>), BuildError> {
        let waiters = alloc::sync::Arc::new(waiters);
        let handle = crate::async_alloc::WakeHandle::new(alloc::sync::Arc::clone(&waiters));
        let arena = self.build_elastic(Some(handle))?;
        Ok((arena, waiters))
    }
}

impl ElasticFixedArenaBuilder<Standard> {
    /// Transition to [`AutoSpill`] mode. Overflow writes copy to heap, freeing
    /// the arena slot immediately.
    ///
    /// Mutually exclusive with `hazmat_raw_access()` at compile time.
    pub fn auto_spill(self) -> ElasticFixedArenaBuilder<AutoSpill> {
        ElasticFixedArenaBuilder {
            base_slots: self.base_slots,
            slot_capacity: self.slot_capacity,
            max_rings: self.max_rings,
            expansion_coefficient: self.expansion_coefficient,
            policy: self.policy,
            config: BuildConfig {
                auto_spill: true,
                ..self.config
            },
            provider: self.provider,
            _mode: PhantomData,
        }
    }

    /// Build the elastic fixed-slot arena, provisioning permanent base ring `0`.
    pub fn build(self) -> Result<ElasticFixedArena, BuildError> {
        self.build_elastic(
            #[cfg(feature = "async-alloc")]
            None,
        )
    }

    /// Build an async-capable elastic fixed-slot arena with the default
    /// [`NotifyWaiters`](crate::NotifyWaiters) notification strategy.
    #[cfg(feature = "async-alloc")]
    pub fn build_async(self) -> Result<crate::AsyncElasticFixedArena, BuildError> {
        self.build_async_with(crate::NotifyWaiters::new(1))
    }

    /// Build an async-capable elastic fixed-slot arena with a custom
    /// [`Waiter`](crate::Waiter) implementation.
    #[cfg(feature = "async-alloc")]
    pub fn build_async_with<W: crate::async_alloc::Waiter>(
        self,
        waiters: W,
    ) -> Result<crate::AsyncElasticFixedArena<W>, BuildError> {
        let (arena, waiters) = self.build_elastic_async_parts(waiters)?;
        Ok(crate::AsyncElasticFixedArena::new(arena, waiters))
    }
}

impl ElasticFixedArenaBuilder<AutoSpill> {
    /// Build the elastic fixed-slot arena with auto-spill enabled.
    pub fn build(self) -> Result<ElasticFixedArena, BuildError> {
        self.build_elastic(
            #[cfg(feature = "async-alloc")]
            None,
        )
    }

    /// Build an async-capable elastic fixed-slot arena with auto-spill and the
    /// default [`NotifyWaiters`](crate::NotifyWaiters) strategy.
    #[cfg(feature = "async-alloc")]
    pub fn build_async(self) -> Result<crate::AsyncElasticFixedArena, BuildError> {
        self.build_async_with(crate::NotifyWaiters::new(1))
    }

    /// Build an async-capable elastic fixed-slot arena with auto-spill and a
    /// custom [`Waiter`](crate::Waiter) implementation.
    #[cfg(feature = "async-alloc")]
    pub fn build_async_with<W: crate::async_alloc::Waiter>(
        self,
        waiters: W,
    ) -> Result<crate::AsyncElasticFixedArena<W>, BuildError> {
        let (arena, waiters) = self.build_elastic_async_parts(waiters)?;
        Ok(crate::AsyncElasticFixedArena::new(arena, waiters))
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl ElasticFixedArenaBuilder<Standard> {
    /// Transition to [`HazmatRaw`] mode.
    ///
    /// Mutually exclusive with [`auto_spill()`](Self::auto_spill) at compile
    /// time.
    ///
    /// ```compile_fail
    /// use core::num::NonZeroUsize;
    /// use arena_alligator::ElasticFixedArena;
    ///
    /// let _ = ElasticFixedArena::with_slot_capacity(
    ///     NonZeroUsize::new(4).unwrap(),
    ///     NonZeroUsize::new(64).unwrap(),
    ///     NonZeroUsize::new(2).unwrap(),
    /// )
    /// .auto_spill()
    /// .hazmat_raw_access();
    /// ```
    ///
    /// ```compile_fail
    /// use core::num::NonZeroUsize;
    /// use arena_alligator::ElasticFixedArena;
    ///
    /// let _ = ElasticFixedArena::with_slot_capacity(
    ///     NonZeroUsize::new(4).unwrap(),
    ///     NonZeroUsize::new(64).unwrap(),
    ///     NonZeroUsize::new(2).unwrap(),
    /// )
    /// .hazmat_raw_access()
    /// .auto_spill();
    /// ```
    pub fn hazmat_raw_access(self) -> ElasticFixedArenaBuilder<HazmatRaw> {
        ElasticFixedArenaBuilder {
            base_slots: self.base_slots,
            slot_capacity: self.slot_capacity,
            max_rings: self.max_rings,
            expansion_coefficient: self.expansion_coefficient,
            policy: self.policy,
            config: self.config,
            provider: self.provider,
            _mode: PhantomData,
        }
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl ElasticFixedArenaBuilder<HazmatRaw> {
    /// Build a raw-access elastic fixed-slot arena.
    pub fn build(self) -> Result<RawElasticFixedArena, BuildError> {
        self.build_elastic(
            #[cfg(feature = "async-alloc")]
            None,
        )
        .map(RawElasticFixedArena)
    }

    /// Build an async raw-access elastic fixed-slot arena with the default
    /// [`NotifyWaiters`](crate::NotifyWaiters) notification strategy.
    #[cfg(feature = "async-alloc")]
    pub fn build_async(self) -> Result<crate::hazmat::AsyncRawElasticFixedArena, BuildError> {
        self.build_async_with(crate::NotifyWaiters::new(1))
    }

    /// Build an async raw-access elastic fixed-slot arena with a custom
    /// [`Waiter`](crate::Waiter) implementation.
    #[cfg(feature = "async-alloc")]
    pub fn build_async_with<W: crate::async_alloc::Waiter>(
        self,
        waiters: W,
    ) -> Result<crate::hazmat::AsyncRawElasticFixedArena<W>, BuildError> {
        let (arena, waiters) = self.build_elastic_async_parts(waiters)?;
        Ok(crate::hazmat::AsyncRawElasticFixedArena::new(
            RawElasticFixedArena(arena),
            waiters,
        ))
    }
}

/// Hazmat raw-access wrapper around [`ElasticFixedArena`].
///
/// Derefs to [`ElasticFixedArena`] for normal allocation and adds
/// [`raw_alloc()`](Self::raw_alloc).
#[cfg(feature = "hazmat-raw-access")]
#[derive(Clone)]
pub struct RawElasticFixedArena(pub(crate) ElasticFixedArena);

#[cfg(feature = "hazmat-raw-access")]
impl core::ops::Deref for RawElasticFixedArena {
    type Target = ElasticFixedArena;

    fn deref(&self) -> &ElasticFixedArena {
        &self.0
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl fmt::Debug for RawElasticFixedArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("RawElasticFixedArena")
            .field(&self.0)
            .finish()
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl RawElasticFixedArena {
    /// Allocate a [`RawRegion`](crate::hazmat::RawRegion) from an active ring,
    /// expanding dynamically up to `max_rings` as needed.
    ///
    /// Per-ring metadata attached by a custom provisioning callback is
    /// readable in O(1) via
    /// [`RawRegion::ring_meta()`](crate::hazmat::RawRegion::ring_meta).
    pub fn raw_alloc(&self) -> Result<crate::hazmat::RawRegion, AllocError> {
        let (managed, slot_idx, in_backoff) = self.0.claim_slot()?;
        let (ptr, offset, slot_capacity) = {
            let ring = managed.ring();
            let inner = &ring.inner;
            let offset = slot_idx * inner.slot_capacity;
            (inner.ptr, offset, inner.slot_capacity)
        };

        let guard = ClaimedSlotGuard::new(managed, slot_idx);
        // SAFETY: `slot_idx` was exclusively claimed from `inner.bitmap`.
        unsafe { guard.managed.ring().inner.zero_if_cold(slot_idx) };

        self.0.maybe_preemptive_expand(in_backoff);
        Ok(crate::hazmat::RawRegion::new(
            Allocation::ElasticFixed {
                ring: guard.into_managed(),
                slot_idx,
            },
            ptr,
            offset,
            slot_capacity,
        ))
    }
}

/// Pre-compute and validate slot counts and layouts for every ring
/// `0..max_rings` using `#![no_std]` pure-`core` ceiling arithmetic.
fn prevalidate_fixed_ring_slots(
    base_slots: usize,
    aligned_capacity: usize,
    alignment: usize,
    max_rings: usize,
    coeff: f64,
) -> Result<Box<[usize]>, BuildError> {
    if !coeff.is_finite() || coeff < 1.0 {
        return Err(BuildError::InvalidElasticPolicy);
    }

    // Validate minimum aggregate geometry BEFORE allocating the `slots` Vec so
    // an extreme `max_rings` (e.g. `NonZeroUsize::MAX`) returns `SizeOverflow`
    // rather than panicking or aborting inside `Vec::with_capacity`.
    let base_bytes = base_slots
        .checked_mul(aligned_capacity)
        .ok_or(BuildError::SizeOverflow)?;
    Layout::from_size_align(base_bytes, alignment).map_err(|_| BuildError::SizeOverflow)?;
    max_rings
        .checked_mul(base_slots)
        .ok_or(BuildError::SizeOverflow)?;
    max_rings
        .checked_mul(base_bytes)
        .ok_or(BuildError::SizeOverflow)?;

    let mut slots = Vec::new();
    slots
        .try_reserve_exact(max_rings)
        .map_err(|_| BuildError::OutOfMemory)?;

    let mut cur = base_slots;
    let mut total_slots_sum: usize = 0;
    let mut total_bytes_sum: usize = 0;

    for i in 0..max_rings {
        if i > 0 {
            cur = ceil_mul_usize(cur, coeff).ok_or(BuildError::SizeOverflow)?;
        }
        let ring_bytes = cur
            .checked_mul(aligned_capacity)
            .ok_or(BuildError::SizeOverflow)?;
        Layout::from_size_align(ring_bytes, alignment).map_err(|_| BuildError::SizeOverflow)?;
        total_slots_sum = total_slots_sum
            .checked_add(cur)
            .ok_or(BuildError::SizeOverflow)?;
        total_bytes_sum = total_bytes_sum
            .checked_add(ring_bytes)
            .ok_or(BuildError::SizeOverflow)?;
        slots.push(cur);
    }

    let _ = (total_slots_sum, total_bytes_sum);
    Ok(slots.into_boxed_slice())
}

/// Pure-`core` (`#![no_std]`) computation of `ceil(value * coeff)` for
/// `coeff >= 1.0`.
pub(crate) fn ceil_mul_usize(value: usize, coeff: f64) -> Option<usize> {
    if coeff == 1.0 {
        return Some(value);
    }
    let scaled = (value as f64) * coeff;
    // `usize::MAX as f64` rounds up to `2^64` on 64-bit targets, so compare
    // strictly against `2^usize::BITS` to avoid saturating `as usize` at `2^64`.
    let overflow_bound = (1u128 << usize::BITS) as f64;
    if !scaled.is_finite() || scaled >= overflow_bound {
        return None;
    }
    let floor = scaled as usize;
    let ceiled = if (floor as f64) < scaled {
        floor.checked_add(1)?
    } else {
        floor
    };
    Some(ceiled.max(value))
}
