//! Elastic buddy arena (`ElasticBuddyArena`), builder, metrics, and hazmat
//! raw wrapper.

use core::alloc::Layout;
use core::fmt;
use core::marker::PhantomData;
use core::mem::ManuallyDrop;
use core::num::NonZeroUsize;

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::allocation::Allocation;
use crate::arena::{AutoSpill, BuildConfig, InitPolicy, PageSize, Standard};
use crate::buddy::BuddyArenaInner;
use crate::buffer::Buffer;
use crate::dealloc::Dealloc;
use crate::elastic::controller::{
    ElasticRing, ElasticRingMetrics, ExpandOutcome, ExpandReason, ManagedRing, RingController,
    RingLiveCounter,
};
use crate::elastic::fixed::{DEFAULT_EXPANSION_COEFFICIENT, ceil_mul_usize};
use crate::elastic::policy::ElasticPolicy;
use crate::elastic::provider::{ErasedProvider, ErasedRingRegion, RingRegion, RingSpec};
use crate::error::{AllocError, BuildError};
use crate::geometry::BuddyGeometry;
use crate::sync::Arc;
use crate::sync::atomic::{AtomicUsize, Ordering};
use crate::sync::ring_ref::{self, RingArc, RingWeak};

#[cfg(feature = "hazmat-raw-access")]
use crate::arena::HazmatRaw;

/// Aggregate lifetime counters across all rings (including dropped rings) of
/// one [`ElasticBuddyArena`].
struct ElasticBuddyAggMetrics {
    allocations_ok: AtomicUsize,
    allocations_failed: AtomicUsize,
    frees: AtomicUsize,
    frozen: AtomicUsize,
    spills: AtomicUsize,
    splits: AtomicUsize,
    coalesces: AtomicUsize,
}

impl ElasticBuddyAggMetrics {
    fn new() -> Self {
        Self {
            allocations_ok: AtomicUsize::new(0),
            allocations_failed: AtomicUsize::new(0),
            frees: AtomicUsize::new(0),
            frozen: AtomicUsize::new(0),
            spills: AtomicUsize::new(0),
            splits: AtomicUsize::new(0),
            coalesces: AtomicUsize::new(0),
        }
    }
}

/// Snapshot of [`ElasticBuddyArena`] metrics, combining ring-level lifecycle
/// counters with aggregate buddy allocation counters across all rings
/// (including rings that have already drained and dropped).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ElasticBuddyMetrics {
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
    /// Cumulative failed allocation attempts (`ArenaFull` or `RequestTooLarge`).
    pub allocations_failed: u64,
    /// Cumulative block releases across all rings.
    pub frees: u64,
    /// Cumulative arena-backed freezes across all rings.
    pub frozen: u64,
    /// Cumulative spill transitions from arena-backed to heap-backed storage.
    pub spills: u64,
    /// Cumulative buddy split steps across all rings.
    pub splits: u64,
    /// Cumulative buddy coalesce steps across all rings.
    pub coalesces: u64,
    /// Currently retained arena-backed capacity across all rings in bytes.
    pub bytes_live: usize,
    /// Largest currently allocatable free block across all `Allocating` rings
    /// in bytes.
    pub largest_free_block: usize,
}

/// One buddy backing ring managed by [`RingController`].
pub(crate) struct BuddyRing {
    pub(crate) inner: BuddyArenaInner,
    live: RingLiveCounter,
    agg: Arc<ElasticBuddyAggMetrics>,
    controller: RingWeak<RingController<BuddyRing>>,
    #[cfg(feature = "async-alloc")]
    pub(crate) global_max_order: usize,
}

impl ElasticRing for BuddyRing {
    #[inline]
    fn capacity(&self) -> usize {
        self.inner.total_size
    }
}

impl BuddyRing {
    #[inline]
    pub(crate) fn record_block_freed(&self, block_size: usize) {
        self.live.sub(block_size);
        self.agg.frees.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub(crate) fn record_coalesces(&self, count: usize) {
        self.agg.coalesces.fetch_add(count, Ordering::Relaxed);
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

struct ClaimedBlock {
    managed: RingArc<ManagedRing<BuddyRing>>,
    order: usize,
    block_idx: usize,
    #[cfg(feature = "async-alloc")]
    splits: usize,
    in_backoff: bool,
}

/// RAII rollback guard for a claimed buddy block during post-claim work
/// (`zero_if_cold`, `wake_for_split`, `maybe_preemptive_expand`).
///
/// Publishes the coalesced block back to the bitmap on unwind and notifies
/// waiters while containing any secondary custom-waiter panic so unwinding
/// cannot abort.
struct ClaimedBlockGuard {
    managed: ManuallyDrop<RingArc<ManagedRing<BuddyRing>>>,
    order: usize,
    block_idx: usize,
}

impl ClaimedBlockGuard {
    fn new(managed: RingArc<ManagedRing<BuddyRing>>, order: usize, block_idx: usize) -> Self {
        Self {
            managed: ManuallyDrop::new(managed),
            order,
            block_idx,
        }
    }

    fn into_managed(self) -> RingArc<ManagedRing<BuddyRing>> {
        let mut this = ManuallyDrop::new(self);
        // SAFETY: `this` is wrapped in `ManuallyDrop`, so `Drop` will not run
        // and `managed` is moved out exactly once.
        unsafe { ManuallyDrop::take(&mut this.managed) }
    }
}

impl Drop for ClaimedBlockGuard {
    fn drop(&mut self) {
        // SAFETY: `into_managed` suppresses `Drop`, so `managed` is valid here.
        let managed = unsafe { ManuallyDrop::take(&mut self.managed) };
        let ring = managed.ring();
        let block_size = ring.inner.block_size(self.order);
        // SAFETY: this guard exclusively owns `(self.order, self.block_idx)`.
        unsafe { ring.inner.scrub_on_release(self.order, self.block_idx) };
        ring.record_block_freed(block_size);
        let (final_order, coalesces) = ring.inner.free_and_coalesce(self.order, self.block_idx);
        if coalesces > 0 {
            ring.record_coalesces(coalesces);
        }
        // Deliver wake AFTER publishing the coalesced block so parked waiters
        // are not stranded if a provider panics during preemptive expansion,
        // while containing any secondary custom-waiter panic to prevent a
        // double-panic abort.
        #[cfg(feature = "async-alloc")]
        if let Some(wake_handle) = &ring.inner.wake_handle {
            let wake_order = if final_order < ring.global_max_order && managed.can_expand() {
                ring.global_max_order
            } else {
                final_order
            };
            crate::async_alloc::wake_containing_secondary_panic(|| {
                wake_handle.wake(wake_order);
            });
        }
        #[cfg(not(feature = "async-alloc"))]
        let _ = final_order;
        if managed.has_quiesce_candidate() {
            ring.maybe_quiesce();
        }
    }
}

struct ValidatedBuddyRings {
    geometries: Box<[BuddyGeometry]>,
    capacities: Box<[usize]>,
}

/// Pre-validated immutable configuration shared across clones of an
/// [`ElasticBuddyArena`].
struct ElasticBuddyConfig {
    min_block_size: usize,
    max_ring_size: usize,
    auto_spill: bool,
    init_policy: InitPolicy,
    page_size: Option<usize>,
    geometries: Box<[BuddyGeometry]>,
    provider: Option<ErasedProvider>,
    #[cfg(feature = "async-alloc")]
    wake_handle: Option<crate::async_alloc::BuddyWakeHandle>,
}

impl ElasticBuddyConfig {
    fn spec_for(&self, ring_index: usize) -> RingSpec {
        let geo = self.geometries[ring_index];
        let total_size = geo.total_size();
        let min_block_size = geo.min_block_size();
        RingSpec {
            ring_index,
            slot_count: total_size / min_block_size,
            slot_capacity: min_block_size,
            total_size,
            alignment: geo.alignment(),
        }
    }

    fn build_buddy_inner(&self, ring_index: usize) -> Result<BuddyArenaInner, BuildError> {
        let geo = self.geometries[ring_index];
        let spec = self.spec_for(ring_index);
        match &self.provider {
            None => BuddyArenaInner::new_heap_fallible(
                geo,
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
                    BuddyArenaInner::new_raw_erased(
                        ptr,
                        region.len,
                        geo,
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
        agg: Arc<ElasticBuddyAggMetrics>,
        controller: RingWeak<RingController<BuddyRing>>,
    ) -> Result<BuddyRing, BuildError> {
        let inner = self.build_buddy_inner(ring_index)?;
        Ok(BuddyRing {
            inner,
            live,
            agg,
            controller,
            #[cfg(feature = "async-alloc")]
            global_max_order: self.geometries[self.geometries.len() - 1].max_order(),
        })
    }
}

struct ElasticBuddyInner {
    controller: RingArc<RingController<BuddyRing>>,
    config: ElasticBuddyConfig,
    agg: Arc<ElasticBuddyAggMetrics>,
    #[cfg(feature = "async-alloc")]
    waiting: Arc<AtomicUsize>,
}

/// Elastic buddy arena allocator supporting dynamic ring expansion and
/// contraction across variable-size power-of-two blocks.
///
/// Manages up to `max_rings` buddy backing rings (`0..max_rings`). Ring `0` is
/// permanently open. Higher rings open on demand when live byte utilization
/// crosses [`ElasticPolicy`]'s expansion threshold, when all open rings are
/// fragmented / full for the requested order, or when a larger ring is needed
/// under `expansion_coefficient > 1.0`. Requests exceeding the largest ring's
/// capacity fail fast with [`AllocError::RequestTooLarge`].
///
/// Cheap to clone; clones share the same controller and backing rings.
#[derive(Clone)]
pub struct ElasticBuddyArena {
    inner: Arc<ElasticBuddyInner>,
}

impl fmt::Debug for ElasticBuddyArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ElasticBuddyArena")
            .field("min_block_size", &self.inner.config.min_block_size)
            .field("max_ring_size", &self.inner.config.max_ring_size)
            .field("max_rings", &self.inner.controller.max_rings())
            .field("active_rings", &(self.inner.controller.alloc_top() + 1))
            .finish()
    }
}

impl ElasticBuddyArena {
    /// Create a builder for an elastic buddy arena.
    ///
    /// - `base_geometry`: validated [`BuddyGeometry`] for permanent base ring
    ///   `0` (and every subsequent ring when `expansion_coefficient == 1.0`).
    /// - `max_rings`: hard ceiling on total backing rings (`>= 1`).
    pub fn builder(
        base_geometry: BuddyGeometry,
        max_rings: NonZeroUsize,
    ) -> ElasticBuddyArenaBuilder {
        ElasticBuddyArenaBuilder {
            base_geometry,
            max_rings,
            expansion_coefficient: DEFAULT_EXPANSION_COEFFICIENT,
            policy: ElasticPolicy::default(),
            config: BuildConfig::new(),
            provider: None,
            _mode: PhantomData,
        }
    }

    /// Smallest allocatable block size in bytes (uniform across all rings).
    pub fn min_block_size(&self) -> usize {
        self.inner.config.min_block_size
    }

    /// Capacity in bytes of the largest configured ring (`ring[max_rings - 1]`).
    ///
    /// Any request whose rounded power-of-two block size exceeds this value
    /// fails immediately with [`AllocError::RequestTooLarge`].
    pub fn max_ring_size(&self) -> usize {
        self.inner.config.max_ring_size
    }

    /// Configured ring ceiling (`max_rings`).
    pub fn max_rings(&self) -> usize {
        self.inner.controller.max_rings()
    }

    /// Snapshot current elastic and aggregate buddy metrics.
    pub fn metrics(&self) -> ElasticBuddyMetrics {
        let rm: ElasticRingMetrics = self.inner.controller.metrics();
        let bytes_live = self.inner.controller.total_live();
        let largest_free_block = self.inner.controller.fold_active(0usize, |best, m| {
            best.max(m.ring().inner.largest_free_block())
        });
        ElasticBuddyMetrics {
            active_rings: rm.active_rings,
            quiescing_rings: rm.quiescing_rings,
            max_rings: rm.max_rings,
            active_capacity: rm.active_capacity,
            draining_capacity: rm.draining_capacity,
            live_capacity: rm.live_capacity,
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
            splits: self.inner.agg.splits.load(Ordering::Relaxed) as u64,
            coalesces: self.inner.agg.coalesces.load(Ordering::Relaxed) as u64,
            bytes_live,
            largest_free_block,
        }
    }

    /// Allocate a buddy-backed [`Buffer`] with at least `len` bytes of
    /// capacity, expanding dynamically up to `max_rings` if utilization crosses
    /// the configured threshold or all open rings are full/fragmented for the
    /// requested order.
    ///
    /// Fails fast with [`AllocError::RequestTooLarge`] if `len` exceeds the
    /// largest configured ring's capacity. Returns [`AllocError::ArenaFull`] if
    /// all `max_rings` rings are open and cannot satisfy `len`, if provisioning
    /// a new ring fails, or if all currently open rings are full/fragmented
    /// while another thread is concurrently provisioning the next ring.
    pub fn allocate(&self, len: NonZeroUsize) -> Result<Buffer, AllocError> {
        let ClaimedBlock {
            managed,
            order: final_order,
            block_idx: final_block_idx,
            #[cfg(feature = "async-alloc")]
            splits,
            in_backoff,
        } = self.claim_block(len)?;
        let (ptr, auto_spill, offset, user_capacity) = {
            let ring = managed.ring();
            let inner = &ring.inner;
            let block_size = inner.block_size(final_order);
            let offset = final_block_idx * block_size;
            let user_capacity = if inner.cap_capacity {
                len.get().min(block_size)
            } else {
                block_size
            };
            (inner.ptr, inner.auto_spill, offset, user_capacity)
        };

        // Guard the claimed block across zeroing, split wakes, and preemptive
        // expansion so any waiter or provider panic reclaims the block cleanly
        // without re-invoking a potentially repeat-panicking waiter callback.
        let guard = ClaimedBlockGuard::new(managed, final_order, final_block_idx);
        // Cold `InitPolicy::Zero` scrubbing runs AFTER `SlotEntrant` dropped
        // inside `claim_block()`, so `quiesce()` never spins across zeroing.
        // SAFETY: `(final_order, final_block_idx)` is exclusively owned.
        unsafe {
            guard
                .managed
                .ring()
                .inner
                .zero_if_cold(final_order, final_block_idx);
        }

        #[cfg(feature = "async-alloc")]
        if splits > 0 {
            self.wake_for_split(final_order, final_order + splits - 1);
        }
        self.maybe_preemptive_expand(in_backoff);

        Ok(Buffer::new(
            Allocation::ElasticBuddy {
                ring: guard.into_managed(),
                order: final_order,
                block_idx: final_block_idx,
            },
            ptr,
            auto_spill,
            offset,
            user_capacity,
        ))
    }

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
        match outcome {
            ExpandOutcome::Expanded(ring_idx) => self.wake_for_expand(ring_idx, false),
            ExpandOutcome::Reopened(ring_idx) => self.wake_for_expand(ring_idx, true),
            _ => {}
        }
        #[cfg(not(feature = "async-alloc"))]
        let _ = outcome;
    }

    #[cfg(feature = "async-alloc")]
    pub(crate) fn waiting(&self) -> &AtomicUsize {
        &self.inner.waiting
    }

    /// Compute the buddy order for `len` against the largest configured ring
    /// across `0..max_rings`, returning `None` if `len` exceeds `max_ring_size`.
    #[cfg(feature = "async-alloc")]
    pub(crate) fn order_for_max_ring(&self, len: usize) -> Option<usize> {
        let min_block = self.inner.config.min_block_size;
        let size = len.max(min_block).checked_next_power_of_two()?;
        if size > self.inner.config.max_ring_size {
            return None;
        }
        Some(size.trailing_zeros() as usize - min_block.trailing_zeros() as usize)
    }

    /// Wake parked async waiters for the child blocks published by a buddy
    /// split (`lowest..=highest`).
    #[cfg(feature = "async-alloc")]
    #[inline]
    fn wake_for_split(&self, lowest: usize, highest: usize) {
        let Some(wake_handle) = &self.inner.config.wake_handle else {
            return;
        };
        #[cfg(loom)]
        crate::sync::atomic::fence(Ordering::SeqCst);
        if self.inner.waiting.load(Ordering::SeqCst) == 0 {
            return;
        }
        for order in lowest..=highest {
            wake_handle.wake(order);
        }
    }

    /// Maximum buddy order across all configured rings `0..max_rings`.
    #[cfg(feature = "async-alloc")]
    #[inline]
    fn global_max_order(&self) -> usize {
        self.inner.config.geometries[self.inner.config.geometries.len() - 1].max_order()
    }

    /// Wake parked async waiters after a ring expansion or reopen publishes new
    /// capacity.
    #[cfg(feature = "async-alloc")]
    fn wake_for_expand(&self, ring_idx: usize, reopened: bool) {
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
        // Wake up to `global_max_order` (not just `ring_max_order`) so a
        // higher-order waiter parked behind `AlreadyProvisioning` on a smaller
        // intermediate ring wakes and drives the next `FullAt` expansion step.
        let global_max_order = self.global_max_order();
        wake_handle.wake(global_max_order);
        if reopened {
            // A reopened ring may already hold multiple separate free blocks
            // without requiring a split; wake additional waiters up to
            // `ring_max_order` without over-waking higher orders.
            let geo = self.inner.config.geometries[ring_idx];
            let ring_max_order = geo.max_order();
            let max_blocks = geo.total_size() / geo.min_block_size();
            let extra = waiting.min(max_blocks).saturating_sub(1);
            for _ in 0..extra {
                wake_handle.wake(ring_max_order);
            }
        }
    }

    /// Wake one parked waiter per order up to `global_max_order` when a
    /// contending provisioning attempt aborts (`Err` or panic) so waiters that
    /// parked solely on `AlreadyProvisioning` can retry once the slot reverts.
    #[cfg(feature = "async-alloc")]
    fn wake_on_provision_abort(&self) {
        let Some(wake_handle) = &self.inner.config.wake_handle else {
            return;
        };
        crate::sync::atomic::fence(Ordering::SeqCst);
        if self.inner.waiting.load(Ordering::SeqCst) > 0 {
            wake_handle.wake(self.global_max_order());
        }
    }

    /// Claim and split one buddy block satisfying `len` (expanding on `FullAt`
    /// if open rings are full or fragmented), returning
    /// `(managed, final_order, final_block_idx, in_backoff)` after dropping
    /// `SlotEntrant`.
    fn claim_block(&self, len: NonZeroUsize) -> Result<ClaimedBlock, AllocError> {
        let Some(needed_size) = len
            .get()
            .max(self.inner.config.min_block_size)
            .checked_next_power_of_two()
        else {
            self.inner
                .agg
                .allocations_failed
                .fetch_add(1, Ordering::Relaxed);
            return Err(AllocError::RequestTooLarge);
        };
        if needed_size > self.inner.config.max_ring_size {
            self.inner
                .agg
                .allocations_failed
                .fetch_add(1, Ordering::Relaxed);
            return Err(AllocError::RequestTooLarge);
        }

        let in_backoff = self.inner.controller.note_alloc_attempt();

        let provision = |idx: usize, live: RingLiveCounter| {
            let weak = ring_ref::downgrade(&self.inner.controller);
            self.inner
                .config
                .provision_ring(idx, live, Arc::clone(&self.inner.agg), weak)
        };

        #[cfg(not(loom))]
        const MAX_MUTATION_REPROBES: usize = 64;
        #[cfg(loom)]
        const MAX_MUTATION_REPROBES: usize = 0;

        let req_block = len
            .get()
            .max(self.inner.config.min_block_size)
            .next_power_of_two();
        let mut mutation_reprobes = 0usize;
        let mut retries = self.inner.controller.max_rings();
        loop {
            let (in_flight_before, seq_before) =
                self.inner
                    .controller
                    .fold_active((false, 0usize), |(inf, seq), managed| {
                        let (r_inf, r_seq) = managed.ring().inner.mutation_snapshot();
                        (inf || r_inf, seq.wrapping_add(r_seq))
                    });
            match self.inner.controller.probe_alloc(|managed| {
                let ring = managed.ring();
                let target_order = ring.inner.order_for_request(len.get())?;
                let (final_order, final_block_idx, splits) =
                    ring.inner.claim_and_split_tracked(target_order)?;
                let target_size = ring.inner.block_size(target_order);
                ring.live.add(target_size);
                self.inner
                    .agg
                    .allocations_ok
                    .fetch_add(1, Ordering::Relaxed);
                if splits > 0 {
                    self.inner.agg.splits.fetch_add(splits, Ordering::Relaxed);
                }
                Some((managed.clone(), final_order, final_block_idx, splits))
            }) {
                Ok((managed, final_order, final_block_idx, splits)) => {
                    #[cfg(not(feature = "async-alloc"))]
                    let _ = splits;
                    return Ok(ClaimedBlock {
                        managed,
                        order: final_order,
                        block_idx: final_block_idx,
                        #[cfg(feature = "async-alloc")]
                        splits,
                        in_backoff,
                    });
                }
                Err(observed_top) => {
                    // Re-probe ONLY when a split or buddy-coalesce mutation was
                    // in flight before/after our failed scan OR completed during
                    // the scan (`seq_after != seq_before`). Avoids both false
                    // exhaustion/expansion on small rings AND wasted re-probes
                    // under real external fragmentation.
                    if mutation_reprobes < MAX_MUTATION_REPROBES
                        && req_block <= self.inner.config.geometries[observed_top].total_size()
                    {
                        let (in_flight_after, seq_after) = self.inner.controller.fold_active(
                            (false, 0usize),
                            |(inf, seq), managed| {
                                let (r_inf, r_seq) = managed.ring().inner.mutation_snapshot();
                                (inf || r_inf, seq.wrapping_add(r_seq))
                            },
                        );
                        if in_flight_before || in_flight_after || seq_after != seq_before {
                            mutation_reprobes += 1;
                            if mutation_reprobes <= 8 {
                                core::hint::spin_loop();
                            } else {
                                #[cfg(feature = "std")]
                                std::thread::yield_now();
                                #[cfg(not(feature = "std"))]
                                core::hint::spin_loop();
                            }
                            continue;
                        }
                    }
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
                        ExpandOutcome::Expanded(ring_idx) => {
                            #[cfg(feature = "async-alloc")]
                            self.wake_for_expand(ring_idx, false);
                            #[cfg(not(feature = "async-alloc"))]
                            let _ = ring_idx;
                            continue;
                        }
                        ExpandOutcome::Reopened(ring_idx) => {
                            #[cfg(feature = "async-alloc")]
                            self.wake_for_expand(ring_idx, true);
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

/// Builder for [`ElasticBuddyArena`].
///
/// Created via [`ElasticBuddyArena::builder()`]. Follows the same compile-time
/// typestate modes as [`BuddyArenaBuilder`](crate::BuddyArenaBuilder):
/// [`Standard`], [`AutoSpill`], and `HazmatRaw` (with `hazmat-raw-access`).
pub struct ElasticBuddyArenaBuilder<Mode = Standard> {
    base_geometry: BuddyGeometry,
    max_rings: NonZeroUsize,
    expansion_coefficient: f64,
    policy: ElasticPolicy,
    config: BuildConfig,
    provider: Option<ErasedProvider>,
    _mode: PhantomData<Mode>,
}

impl<Mode> ElasticBuddyArenaBuilder<Mode> {
    /// Set the initialization policy for allocated buffers (`Uninit` or `Zero`).
    pub fn init_policy(mut self, policy: InitPolicy) -> Self {
        self.config.init_policy = policy;
        self
    }

    /// Set the page size used for prefaulting self-allocated rings.
    ///
    /// Defaults to [`PageSize::Auto`], which synchronously touches every page
    /// of each newly provisioned ring inside `allocate()` (matching
    /// [`BuddyArena::builder()`](crate::BuddyArenaBuilder::build)). Pass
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

    /// Set the per-ring total-size growth multiplier (`>= 1.0`, finite).
    ///
    /// Ring `i`'s total size is `ceil(total_size(i - 1) * coeff)` snapped up to
    /// the next valid power-of-two multiple of `min_block_size` (preserving
    /// `min_block_size`, `alignment`, and `exact`/`nearest` capacity-capping
    /// semantics). Because buddy ring sizes are powers of two, any coefficient
    /// in `(1.0, 2.0]` doubles each subsequent ring. Because active rings form
    /// a contiguous prefix `0..=alloc_top`, a request larger than the currently
    /// open rings opens intermediate rings in order until a ring large enough
    /// to satisfy it is active. All geometries `0..max_rings` are validated up
    /// front at `build()` time. Default: `1.0`.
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
    /// [`BuddyArena::from_raw`](crate::BuddyArena::from_raw).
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

    fn build_elastic_with_validated(
        self,
        validated: ValidatedBuddyRings,
        #[cfg(feature = "async-alloc")] wake_handle: Option<crate::async_alloc::BuddyWakeHandle>,
    ) -> Result<ElasticBuddyArena, BuildError> {
        let ValidatedBuddyRings {
            geometries,
            capacities,
        } = validated;
        let min_block_size = self.base_geometry.min_block_size();
        let last_geo = geometries[geometries.len() - 1];
        let max_ring_size = last_geo.total_size();

        let page_size = if self.provider.is_some() {
            None
        } else {
            self.config.page_size.resolve()
        };

        let config = ElasticBuddyConfig {
            min_block_size,
            max_ring_size,
            auto_spill: self.config.auto_spill,
            init_policy: self.config.init_policy,
            page_size,
            geometries,
            provider: self.provider,
            #[cfg(feature = "async-alloc")]
            wake_handle,
        };

        let agg = Arc::new(ElasticBuddyAggMetrics::new());

        // Provision base ring 0 before constructing the cyclic `RingController`
        // so any failure surfaces cleanly as `Err(BuildError)`.
        let base_inner = config.build_buddy_inner(0)?;
        let agg_base = Arc::clone(&agg);
        let policy = self.policy;
        #[cfg(feature = "async-alloc")]
        let waiting = Arc::new(AtomicUsize::new(0));
        #[cfg(feature = "async-alloc")]
        let teardown_wake = config.wake_handle.as_ref().map(|wake_handle| {
            crate::elastic::controller::TeardownWake::Buddy {
                wake_handle: wake_handle.clone(),
                waiting: Arc::clone(&waiting),
                global_max_order: last_geo.max_order(),
            }
        });
        let controller = ring_ref::new_cyclic(|weak| {
            #[cfg(feature = "async-alloc")]
            {
                RingController::new_with_teardown_wake(capacities, policy, teardown_wake, |live| {
                    BuddyRing {
                        inner: base_inner,
                        live,
                        agg: agg_base,
                        controller: weak.clone(),
                        global_max_order: last_geo.max_order(),
                    }
                })
            }
            #[cfg(not(feature = "async-alloc"))]
            {
                RingController::new(capacities, policy, |live| BuddyRing {
                    inner: base_inner,
                    live,
                    agg: agg_base,
                    controller: weak.clone(),
                })
            }
        });

        Ok(ElasticBuddyArena {
            inner: Arc::new(ElasticBuddyInner {
                controller,
                config,
                agg,
                #[cfg(feature = "async-alloc")]
                waiting,
            }),
        })
    }

    fn build_elastic(self) -> Result<ElasticBuddyArena, BuildError> {
        self.policy.validate()?;
        let validated = prevalidate_buddy_ring_geometries(
            self.base_geometry,
            self.max_rings.get(),
            self.expansion_coefficient,
        )?;
        self.build_elastic_with_validated(
            validated,
            #[cfg(feature = "async-alloc")]
            None,
        )
    }

    #[cfg(feature = "async-alloc")]
    fn build_elastic_async_parts<W: crate::async_alloc::BuddyWaiter>(
        self,
        make_waiters: impl FnOnce(usize) -> W,
    ) -> Result<(ElasticBuddyArena, alloc::sync::Arc<W>), BuildError> {
        self.policy.validate()?;
        let validated = prevalidate_buddy_ring_geometries(
            self.base_geometry,
            self.max_rings.get(),
            self.expansion_coefficient,
        )?;
        let num_orders = validated.geometries[validated.geometries.len() - 1].max_order() + 1;
        let waiters = alloc::sync::Arc::new(make_waiters(num_orders));
        let handle = crate::async_alloc::BuddyWakeHandle::new(alloc::sync::Arc::clone(&waiters));
        let arena = self.build_elastic_with_validated(validated, Some(handle))?;
        Ok((arena, waiters))
    }
}

impl ElasticBuddyArenaBuilder<Standard> {
    /// Transition to [`AutoSpill`] mode. Overflow writes copy to heap, freeing
    /// the buddy block immediately.
    ///
    /// Mutually exclusive with `hazmat_raw_access()` at compile time.
    pub fn auto_spill(self) -> ElasticBuddyArenaBuilder<AutoSpill> {
        ElasticBuddyArenaBuilder {
            base_geometry: self.base_geometry,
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

    /// Build the elastic buddy arena, provisioning permanent base ring `0`.
    pub fn build(self) -> Result<ElasticBuddyArena, BuildError> {
        self.build_elastic()
    }

    /// Build an async-capable elastic buddy arena with the default
    /// [`NotifyWaiters`](crate::NotifyWaiters) notification strategy.
    #[cfg(feature = "async-alloc")]
    pub fn build_async(self) -> Result<crate::AsyncElasticBuddyArena, BuildError> {
        let (arena, waiters) = self.build_elastic_async_parts(crate::NotifyWaiters::new)?;
        Ok(crate::AsyncElasticBuddyArena::new(arena, waiters))
    }

    /// Build an async-capable elastic buddy arena with a custom
    /// [`BuddyWaiter`](crate::BuddyWaiter) implementation.
    #[cfg(feature = "async-alloc")]
    pub fn build_async_with<W: crate::async_alloc::BuddyWaiter>(
        self,
        waiters: W,
    ) -> Result<crate::AsyncElasticBuddyArena<W>, BuildError> {
        let (arena, waiters) = self.build_elastic_async_parts(|_| waiters)?;
        Ok(crate::AsyncElasticBuddyArena::new(arena, waiters))
    }
}

impl ElasticBuddyArenaBuilder<AutoSpill> {
    /// Build the elastic buddy arena with auto-spill enabled.
    pub fn build(self) -> Result<ElasticBuddyArena, BuildError> {
        self.build_elastic()
    }

    /// Build an async-capable elastic buddy arena with auto-spill and the
    /// default [`NotifyWaiters`](crate::NotifyWaiters) strategy.
    #[cfg(feature = "async-alloc")]
    pub fn build_async(self) -> Result<crate::AsyncElasticBuddyArena, BuildError> {
        let (arena, waiters) = self.build_elastic_async_parts(crate::NotifyWaiters::new)?;
        Ok(crate::AsyncElasticBuddyArena::new(arena, waiters))
    }

    /// Build an async-capable elastic buddy arena with auto-spill and a custom
    /// [`BuddyWaiter`](crate::BuddyWaiter) implementation.
    #[cfg(feature = "async-alloc")]
    pub fn build_async_with<W: crate::async_alloc::BuddyWaiter>(
        self,
        waiters: W,
    ) -> Result<crate::AsyncElasticBuddyArena<W>, BuildError> {
        let (arena, waiters) = self.build_elastic_async_parts(|_| waiters)?;
        Ok(crate::AsyncElasticBuddyArena::new(arena, waiters))
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl ElasticBuddyArenaBuilder<Standard> {
    /// Transition to [`HazmatRaw`] mode.
    ///
    /// Mutually exclusive with [`auto_spill()`](Self::auto_spill) at compile
    /// time.
    ///
    /// ```compile_fail
    /// use core::num::NonZeroUsize;
    /// use arena_alligator::{BuddyGeometry, ElasticBuddyArena};
    ///
    /// let geo = BuddyGeometry::exact(
    ///     NonZeroUsize::new(4096).unwrap(),
    ///     NonZeroUsize::new(512).unwrap(),
    /// )
    /// .unwrap();
    /// let _ = ElasticBuddyArena::builder(geo, NonZeroUsize::new(2).unwrap())
    ///     .auto_spill()
    ///     .hazmat_raw_access();
    /// ```
    ///
    /// ```compile_fail
    /// use core::num::NonZeroUsize;
    /// use arena_alligator::{BuddyGeometry, ElasticBuddyArena};
    ///
    /// let geo = BuddyGeometry::exact(
    ///     NonZeroUsize::new(4096).unwrap(),
    ///     NonZeroUsize::new(512).unwrap(),
    /// )
    /// .unwrap();
    /// let _ = ElasticBuddyArena::builder(geo, NonZeroUsize::new(2).unwrap())
    ///     .hazmat_raw_access()
    ///     .auto_spill();
    /// ```
    pub fn hazmat_raw_access(self) -> ElasticBuddyArenaBuilder<HazmatRaw> {
        ElasticBuddyArenaBuilder {
            base_geometry: self.base_geometry,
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
impl ElasticBuddyArenaBuilder<HazmatRaw> {
    /// Build a raw-access elastic buddy arena.
    pub fn build(self) -> Result<RawElasticBuddyArena, BuildError> {
        self.build_elastic().map(RawElasticBuddyArena)
    }

    /// Build an async raw-access elastic buddy arena with the default
    /// [`NotifyWaiters`](crate::NotifyWaiters) notification strategy.
    #[cfg(feature = "async-alloc")]
    pub fn build_async(self) -> Result<crate::hazmat::AsyncRawElasticBuddyArena, BuildError> {
        let (arena, waiters) = self.build_elastic_async_parts(crate::NotifyWaiters::new)?;
        Ok(crate::hazmat::AsyncRawElasticBuddyArena::new(
            RawElasticBuddyArena(arena),
            waiters,
        ))
    }

    /// Build an async raw-access elastic buddy arena with a custom
    /// [`BuddyWaiter`](crate::BuddyWaiter) implementation.
    #[cfg(feature = "async-alloc")]
    pub fn build_async_with<W: crate::async_alloc::BuddyWaiter>(
        self,
        waiters: W,
    ) -> Result<crate::hazmat::AsyncRawElasticBuddyArena<W>, BuildError> {
        let (arena, waiters) = self.build_elastic_async_parts(|_| waiters)?;
        Ok(crate::hazmat::AsyncRawElasticBuddyArena::new(
            RawElasticBuddyArena(arena),
            waiters,
        ))
    }
}

/// Hazmat raw-access wrapper around [`ElasticBuddyArena`].
///
/// Derefs to [`ElasticBuddyArena`] for normal allocation and adds
/// [`raw_alloc()`](Self::raw_alloc).
#[cfg(feature = "hazmat-raw-access")]
#[derive(Clone)]
pub struct RawElasticBuddyArena(pub(crate) ElasticBuddyArena);

#[cfg(feature = "hazmat-raw-access")]
impl core::ops::Deref for RawElasticBuddyArena {
    type Target = ElasticBuddyArena;

    fn deref(&self) -> &ElasticBuddyArena {
        &self.0
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl fmt::Debug for RawElasticBuddyArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("RawElasticBuddyArena")
            .field(&self.0)
            .finish()
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl RawElasticBuddyArena {
    /// Allocate a [`RawRegion`](crate::hazmat::RawRegion) from an active buddy
    /// ring, expanding dynamically up to `max_rings` as needed.
    ///
    /// Per-ring metadata attached by a custom provisioning callback is
    /// readable in O(1) via
    /// [`RawRegion::ring_meta()`](crate::hazmat::RawRegion::ring_meta).
    pub fn raw_alloc(&self, len: NonZeroUsize) -> Result<crate::hazmat::RawRegion, AllocError> {
        let ClaimedBlock {
            managed,
            order: final_order,
            block_idx: final_block_idx,
            #[cfg(feature = "async-alloc")]
            splits,
            in_backoff,
        } = self.0.claim_block(len)?;
        let (ptr, offset, user_capacity) = {
            let ring = managed.ring();
            let inner = &ring.inner;
            let block_size = inner.block_size(final_order);
            let offset = final_block_idx * block_size;
            let user_capacity = if inner.cap_capacity {
                len.get().min(block_size)
            } else {
                block_size
            };
            (inner.ptr, offset, user_capacity)
        };

        let guard = ClaimedBlockGuard::new(managed, final_order, final_block_idx);
        // SAFETY: `(final_order, final_block_idx)` is exclusively owned.
        unsafe {
            guard
                .managed
                .ring()
                .inner
                .zero_if_cold(final_order, final_block_idx);
        }

        #[cfg(feature = "async-alloc")]
        if splits > 0 {
            self.0.wake_for_split(final_order, final_order + splits - 1);
        }
        self.0.maybe_preemptive_expand(in_backoff);

        Ok(crate::hazmat::RawRegion::new(
            Allocation::ElasticBuddy {
                ring: guard.into_managed(),
                order: final_order,
                block_idx: final_block_idx,
            },
            ptr,
            offset,
            user_capacity,
        ))
    }
}

/// Pre-compute and validate buddy geometries and total-byte capacities for
/// every ring `0..max_rings`.
fn prevalidate_buddy_ring_geometries(
    base_geometry: BuddyGeometry,
    max_rings: usize,
    coeff: f64,
) -> Result<ValidatedBuddyRings, BuildError> {
    if !coeff.is_finite() || coeff < 1.0 {
        return Err(BuildError::InvalidElasticPolicy);
    }

    let base_total = base_geometry.total_size();
    Layout::from_size_align(base_total, base_geometry.alignment())
        .map_err(|_| BuildError::SizeOverflow)?;
    max_rings
        .checked_mul(base_total)
        .ok_or(BuildError::SizeOverflow)?;

    if coeff > 1.0 {
        // Because buddy `total_size` is always a power of two, any `coeff > 1.0`
        // at least doubles every subsequent ring, so `max_rings` exceeding
        // `usize::BITS` is guaranteed to overflow. Validate the progression
        // before reserving heap storage so huge `max_rings` fails fast with
        // `SizeOverflow` instead of attempting a multi-GB allocation.
        let mut dry_geo = base_geometry;
        let mut total_bytes_sum: usize = 0;
        for i in 0..max_rings {
            if i > 0 {
                let scaled =
                    ceil_mul_usize(dry_geo.total_size(), coeff).ok_or(BuildError::SizeOverflow)?;
                dry_geo = dry_geo.with_scaled_total(scaled)?;
            }
            let ring_bytes = dry_geo.total_size();
            Layout::from_size_align(ring_bytes, dry_geo.alignment())
                .map_err(|_| BuildError::SizeOverflow)?;
            total_bytes_sum = total_bytes_sum
                .checked_add(ring_bytes)
                .ok_or(BuildError::SizeOverflow)?;
        }
        let _ = total_bytes_sum;
    }

    let mut geometries = Vec::new();
    geometries
        .try_reserve_exact(max_rings)
        .map_err(|_| BuildError::OutOfMemory)?;
    let mut capacities = Vec::new();
    capacities
        .try_reserve_exact(max_rings)
        .map_err(|_| BuildError::OutOfMemory)?;

    let mut cur_geo = base_geometry;
    for i in 0..max_rings {
        if i > 0 && coeff > 1.0 {
            let scaled =
                ceil_mul_usize(cur_geo.total_size(), coeff).ok_or(BuildError::SizeOverflow)?;
            cur_geo = cur_geo.with_scaled_total(scaled)?;
        }
        let ring_bytes = cur_geo.total_size();
        geometries.push(cur_geo);
        capacities.push(ring_bytes);
    }

    Ok(ValidatedBuddyRings {
        geometries: geometries.into_boxed_slice(),
        capacities: capacities.into_boxed_slice(),
    })
}
