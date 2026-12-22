use alloc::boxed::Box;
use alloc::vec::Vec;
use core::alloc::Layout;
use core::fmt;
use core::num::NonZeroUsize;

use crate::bitmap::AtomicBitmap;
use crate::buffer::Buffer;
use crate::error::{AllocError, BuildError};
use crate::metrics::{BuddyArenaMetrics, MetricsState};
use crate::sync::Arc;
use crate::sync::atomic::{AtomicUsize, Ordering};

#[cfg_attr(not(test), allow(dead_code))]
pub(crate) struct BuddyArenaInner {
    pub(crate) ptr: *mut u8,
    pub(crate) total_size: usize,
    dealloc_len: usize,
    pub(crate) min_block_size: usize,
    pub(crate) max_order: usize,
    pub(crate) free_bitmaps: Box<[AtomicBitmap]>,
    pub(crate) nonempty_orders: AtomicUsize,
    /// Count of in-flight multi-order split or buddy-coalesce mutations
    /// currently holding a parent block off the free bitmaps while publishing
    /// its children or merged ancestor.
    in_flight_mutations: AtomicUsize,
    /// Monotonic generation counter incremented when a split or coalesce starts
    /// and again when it finishes, closing the window where a mutation finishes
    /// between a failed bitmap scan and the `in_flight_mutations` recheck.
    mutation_seq: AtomicUsize,
    pub(crate) auto_spill: bool,
    pub(crate) cap_capacity: bool,
    pub(crate) init_policy: crate::arena::InitPolicy,
    pub(crate) metrics: MetricsState,
    /// Tracks which order-0 regions have been return-scrubbed. Only present
    /// when `init_policy == Zero`. Write-once: return path sets bits, alloc
    /// path only reads.
    pub(crate) zeroed_bitmap: Option<AtomicBitmap>,
    /// Optional type-erased per-ring metadata (`Option<Box<dyn Any + Send + Sync>>`),
    /// exposed in O(1) via `Buffer::ring_meta` and `RawRegion::ring_meta`.
    pub(crate) meta: Option<Box<dyn core::any::Any + Send + Sync>>,
    dealloc: crate::dealloc::ErasedDealloc,
    #[cfg(feature = "async-alloc")]
    pub(crate) wake_handle: Option<crate::async_alloc::BuddyWakeHandle>,
    /// Number of async allocation calls that are in the wait loop after a
    /// failed attempt. A split reads this count to know if it must wake.
    #[cfg(feature = "async-alloc")]
    pub(crate) waiting: AtomicUsize,
}

// SAFETY: buddy allocations hand out disjoint blocks. Shared metadata access
// is synchronized through atomics in the per-order bitmaps and summary state.
unsafe impl Send for BuddyArenaInner {}
unsafe impl Sync for BuddyArenaInner {}

impl Drop for BuddyArenaInner {
    fn drop(&mut self) {
        // Drop caller metadata (e.g. RDMA `ibv_mr` or DMA registrations)
        // BEFORE releasing backing memory via `Dealloc::dealloc`.
        self.meta = None;
        // SAFETY: ErasedDealloc::dealloc is called exactly once (here).
        unsafe {
            let dealloc =
                core::mem::replace(&mut self.dealloc, crate::dealloc::ErasedDealloc::noop());
            dealloc.dealloc(self.ptr, self.dealloc_len);
        }
    }
}

struct InFlightGuard<'a> {
    in_flight: &'a AtomicUsize,
    seq: &'a AtomicUsize,
}

impl<'a> InFlightGuard<'a> {
    #[inline]
    fn enter(in_flight: &'a AtomicUsize, seq: &'a AtomicUsize) -> Self {
        in_flight.fetch_add(1, Ordering::AcqRel);
        seq.fetch_add(1, Ordering::Release);
        Self { in_flight, seq }
    }
}

impl Drop for InFlightGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.seq.fetch_add(1, Ordering::Release);
        self.in_flight.fetch_sub(1, Ordering::Release);
    }
}

/// Buddy-backed arena allocator.
///
/// Memory is managed in power-of-two blocks over a fixed minimum block size.
/// The builder validates the arena geometry up front; allocation comes later.
#[derive(Clone)]
pub struct BuddyArena {
    pub(crate) inner: Arc<BuddyArenaInner>,
}

impl fmt::Debug for BuddyArena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BuddyArena")
            .field("total_size", &self.inner.total_size)
            .field("min_block_size", &self.inner.min_block_size)
            .field("max_order", &self.inner.max_order)
            .finish()
    }
}

impl BuddyArena {
    /// Create a builder for a buddy arena.
    ///
    /// ```
    /// use core::num::NonZeroUsize;
    /// use arena_alligator::{BuddyArena, BuddyGeometry};
    /// use bytes::BufMut;
    ///
    /// let geo = BuddyGeometry::exact(
    ///     NonZeroUsize::new(1024 * 1024).unwrap(),
    ///     NonZeroUsize::new(256).unwrap(),
    /// ).unwrap();
    /// let arena = BuddyArena::builder(geo).build().unwrap();
    ///
    /// let mut buf = arena.allocate(NonZeroUsize::new(4096).unwrap()).unwrap();
    /// buf.put_slice(b"hello buddy");
    /// let bytes = buf.freeze();
    /// assert_eq!(&bytes[..], b"hello buddy");
    /// ```
    pub fn builder(geometry: crate::geometry::BuddyGeometry) -> BuddyArenaBuilder {
        BuddyArenaBuilder {
            geometry,
            config: crate::arena::BuildConfig::new(),
            _mode: core::marker::PhantomData,
        }
    }

    /// Create a buddy arena from user-provided memory.
    ///
    /// This uses the caller's backing region instead of allocating a new one.
    /// Ownership transfers to the returned builder and then to the arena
    /// produced by [`build()`](RawBackedBuddyArenaBuilder::build). When the
    /// last arena reference drops, the backing region is released through
    /// `dealloc`.
    ///
    /// `hint` controls the derived buddy geometry. The final arena may use
    /// less than `len` bytes if the usable region must be rounded down to a
    /// power-of-two buddy layout.
    ///
    /// # Safety
    ///
    /// - `ptr` must point to a valid, exclusively-owned allocation of at
    ///   least `len` bytes.
    /// - The region must not be accessed through any other mutable or shared
    ///   alias for the lifetime of the arena and any frozen [`Bytes`](bytes::Bytes)
    ///   derived from it.
    /// - The memory must remain valid until `D::dealloc` is called, which
    ///   happens when the last arena reference and last frozen `Bytes`
    ///   derived from it drop.
    /// - `dealloc` must correctly release the original region, or be
    ///   [`NoDealloc`](crate::NoDealloc) if the caller retains
    ///   responsibility for the backing memory.
    ///   For `&'static mut [u8]`, prefer the safe
    ///   [`from_static()`](Self::from_static) wrapper.
    ///
    /// If `build()` returns `Err`, the caller retains ownership of the
    /// memory and remains responsible for releasing it.
    pub unsafe fn from_raw<D: crate::dealloc::Dealloc>(
        ptr: *mut u8,
        len: usize,
        hint: crate::spec::BuddyHint,
        dealloc: D,
    ) -> RawBackedBuddyArenaBuilder<D> {
        RawBackedBuddyArenaBuilder {
            ptr,
            len,
            hint,
            dealloc,
            config: crate::arena::BuildConfig::new_raw_backed(),
            _mode: core::marker::PhantomData,
        }
    }

    /// Build a buddy arena from a `&'static mut` buffer with [`NoDealloc`](crate::NoDealloc).
    ///
    /// This is a safe convenience wrapper over [`from_raw()`](Self::from_raw)
    /// for static buffers (e.g. linker-placed memory in embedded/no_std).
    /// The static lifetime guarantees the memory outlives the arena, and
    /// [`NoDealloc`](crate::NoDealloc) matches the fact that static memory
    /// must not be freed.
    pub fn from_static(
        buf: &'static mut [u8],
        hint: crate::spec::BuddyHint,
    ) -> RawBackedBuddyArenaBuilder<crate::dealloc::NoDealloc> {
        // SAFETY: static lifetime guarantees the memory outlives the arena
        // and all derived Bytes. Exclusive &mut ensures no aliasing.
        // NoDealloc is correct because static memory must not be freed.
        unsafe { Self::from_raw(buf.as_mut_ptr(), buf.len(), hint, crate::dealloc::NoDealloc) }
    }
}

impl BuddyArena {
    /// Total bytes managed by this arena.
    pub fn total_size(&self) -> usize {
        self.inner.total_size
    }

    /// Smallest allocatable block size in bytes.
    pub fn min_block_size(&self) -> usize {
        self.inner.min_block_size
    }

    /// Largest block order in this arena.
    pub fn max_order(&self) -> usize {
        self.inner.max_order
    }

    /// Snapshot current allocator metrics.
    pub fn metrics(&self) -> BuddyArenaMetrics {
        self.inner
            .metrics
            .buddy_snapshot(self.inner.largest_free_block())
    }
}

impl BuddyArena {
    /// Allocate a buddy-backed buffer with at least `len` bytes of capacity.
    pub fn allocate(&self, len: NonZeroUsize) -> Result<Buffer, AllocError> {
        let target_order = self.order_for_request(len.get()).ok_or_else(|| {
            self.inner.metrics.record_alloc_failure();
            AllocError::RequestTooLarge
        })?;

        let (order, block_idx) = self
            .try_allocate_from_summary(target_order)
            .or_else(|| self.try_allocate_from_full_scan(target_order))
            .ok_or_else(|| {
                self.inner.metrics.record_alloc_failure();
                AllocError::ArenaFull
            })?;

        let (final_order, final_block_idx) = self.split_down(order, block_idx, target_order);
        let block_size = self.block_size(final_order);
        let offset = self.block_offset(final_order, final_block_idx);

        // SAFETY: `(final_order, final_block_idx)` is exclusively owned.
        unsafe { self.inner.zero_if_cold(final_order, final_block_idx) };

        self.inner.metrics.record_alloc_success(block_size);

        let user_capacity = if self.inner.cap_capacity {
            len.get().min(block_size)
        } else {
            block_size
        };

        Ok(Buffer::new(
            crate::allocation::Allocation::Buddy {
                inner: self.inner.clone(),
                order: final_order,
                block_idx: final_block_idx,
            },
            self.inner.ptr,
            self.inner.auto_spill,
            offset,
            user_capacity,
        ))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn auto_spill_enabled(&self) -> bool {
        self.inner.auto_spill
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn nonempty_orders(&self) -> usize {
        self.inner.nonempty_orders.load(Ordering::Relaxed)
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn free_block_count(&self, order: usize) -> usize {
        self.inner.free_bitmaps[order].free_count()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_block_free(&self, order: usize, block_idx: usize) -> bool {
        self.inner.free_bitmaps[order].is_free(block_idx)
    }

    pub(crate) fn order_for_request(&self, len: usize) -> Option<usize> {
        self.inner.order_for_request(len)
    }

    pub(crate) fn try_allocate_from_summary(&self, target_order: usize) -> Option<(usize, usize)> {
        let summary = self.inner.nonempty_orders.load(Ordering::Acquire);
        self.inner
            .try_claim_from_orders(target_order, Some(summary))
    }

    pub(crate) fn try_allocate_from_full_scan(
        &self,
        target_order: usize,
    ) -> Option<(usize, usize)> {
        self.inner.try_claim_from_orders(target_order, None)
    }

    pub(crate) fn split_down(
        &self,
        order: usize,
        block_idx: usize,
        target_order: usize,
    ) -> (usize, usize) {
        let (order, block_idx, split_steps) =
            self.inner.split_down_raw(order, block_idx, target_order);

        if split_steps > 0 {
            self.inner.metrics.record_splits(split_steps);
            #[cfg(feature = "async-alloc")]
            self.wake_for_split(order, order + split_steps - 1);
        }

        (order, block_idx)
    }

    /// Wakes for the blocks that a split made available: one block of each
    /// order from `lowest` to `highest`.
    ///
    /// The free that made the parent block available gave one wake to each
    /// order. The children can serve more waiters than that, so each child
    /// gets its own wake.
    #[cfg(feature = "async-alloc")]
    #[inline]
    fn wake_for_split(&self, lowest: usize, highest: usize) {
        let Some(wake_handle) = &self.inner.wake_handle else {
            return;
        };
        // Loom gives a SeqCst load the guarantees of an Acquire load only.
        // This fence gives the model the order that the load below has
        // against the fence in the wait loop.
        #[cfg(loom)]
        crate::sync::atomic::fence(Ordering::SeqCst);
        // Most allocations split, so a split with no call in the wait loop
        // must cost one load. The wait loop adds to this count before its
        // fence. Thus a call that this load does not see makes its retry
        // after the children are in the bitmaps, and the retry finds them.
        if self.inner.waiting.load(Ordering::SeqCst) == 0 {
            return;
        }
        for order in lowest..=highest {
            wake_handle.wake(order);
        }
    }

    pub(crate) fn block_size(&self, order: usize) -> usize {
        self.inner.block_size(order)
    }

    pub(crate) fn block_offset(&self, order: usize, block_idx: usize) -> usize {
        block_idx * self.block_size(order)
    }
}

/// Builder for a buddy arena backed by user-provided memory.
///
/// Created via [`BuddyArena::from_raw()`] or [`BuddyArena::from_static()`].
///
/// The `Mode` parameter mirrors [`BuddyArenaBuilder`]:
///
/// - [`Standard`](crate::Standard) (default): builds [`BuddyArena`]. Can
///   transition to [`AutoSpill`](crate::AutoSpill) or
///   [`HazmatRaw`](crate::HazmatRaw).
/// - [`AutoSpill`](crate::AutoSpill): builds [`BuddyArena`] with heap
///   overflow fallback.
/// - [`HazmatRaw`](crate::HazmatRaw): builds
///   [`RawBuddyArena`](crate::hazmat::RawBuddyArena) with raw pointer access.
///   Requires the `hazmat-raw-access` feature. With the `async-alloc` feature
///   also enabled, `build_async()` returns an
///   [`AsyncRawBuddyArena`](crate::hazmat::AsyncRawBuddyArena).
///
/// Raw-backed builders never prefault caller-provided memory.
pub struct RawBackedBuddyArenaBuilder<D: crate::dealloc::Dealloc, Mode = crate::arena::Standard> {
    ptr: *mut u8,
    len: usize,
    hint: crate::spec::BuddyHint,
    dealloc: D,
    config: crate::arena::BuildConfig,
    _mode: core::marker::PhantomData<Mode>,
}

impl<D: crate::dealloc::Dealloc, Mode> RawBackedBuddyArenaBuilder<D, Mode> {
    /// Set the initialization policy for allocated buffers.
    ///
    /// [`InitPolicy::Zero`](crate::InitPolicy::Zero) zeroes visible block
    /// capacity on first allocation and on return, matching the standard
    /// buddy builder path.
    pub fn init_policy(mut self, policy: crate::arena::InitPolicy) -> Self {
        self.config.init_policy = policy;
        self
    }

    fn build_raw(
        self,
        #[cfg(feature = "async-alloc")] waker: Option<crate::async_alloc::BuddyWakeHandle>,
    ) -> Result<BuddyArena, BuildError> {
        if self.ptr.is_null() {
            return Err(BuildError::NullPointer);
        }

        let (min_block_size, max_order) = self.hint.resolve(self.len)?;

        let mut free_bitmaps = Vec::new();
        free_bitmaps
            .try_reserve_exact(max_order + 1)
            .map_err(|_| BuildError::OutOfMemory)?;
        for order in 0..=max_order {
            let block_count = blocks_at_order(max_order, order);
            free_bitmaps.push(AtomicBitmap::try_new_empty(block_count)?);
        }
        free_bitmaps[max_order].free(0);

        let order0_count = blocks_at_order(max_order, 0);
        let total_usable = min_block_size << max_order;

        let zeroed_bitmap = match self.config.init_policy {
            crate::arena::InitPolicy::Zero => Some(AtomicBitmap::try_new_empty(order0_count)?),
            crate::arena::InitPolicy::Uninit => None,
        };
        let dealloc = crate::dealloc::ErasedDealloc::try_new(self.dealloc)
            .map_err(|_| BuildError::OutOfMemory)?;

        let inner = BuddyArenaInner {
            ptr: self.ptr,
            total_size: total_usable,
            dealloc_len: self.len,
            min_block_size,
            max_order,
            free_bitmaps: free_bitmaps.into_boxed_slice(),
            nonempty_orders: AtomicUsize::new(1usize << max_order),
            in_flight_mutations: AtomicUsize::new(0),
            mutation_seq: AtomicUsize::new(0),
            auto_spill: self.config.auto_spill,
            cap_capacity: false,
            init_policy: self.config.init_policy,
            metrics: MetricsState::new(total_usable),
            zeroed_bitmap,
            meta: None,
            dealloc,
            #[cfg(feature = "async-alloc")]
            wake_handle: waker,
            #[cfg(feature = "async-alloc")]
            waiting: AtomicUsize::new(0),
        };

        Ok(BuddyArena {
            inner: Arc::new(inner),
        })
    }

    #[cfg(feature = "async-alloc")]
    fn build_raw_async_default(
        self,
    ) -> Result<
        (
            BuddyArena,
            alloc::sync::Arc<crate::async_alloc::NotifyWaiters>,
        ),
        BuildError,
    > {
        if self.ptr.is_null() {
            return Err(BuildError::NullPointer);
        }
        let (_, max_order) = self.hint.resolve(self.len)?;
        self.build_raw_async_parts(crate::async_alloc::NotifyWaiters::new(max_order + 1))
    }

    #[cfg(feature = "async-alloc")]
    fn build_raw_async_parts<W>(
        self,
        waiters: W,
    ) -> Result<(BuddyArena, alloc::sync::Arc<W>), BuildError>
    where
        W: crate::async_alloc::BuddyWaiter,
    {
        let waiters = alloc::sync::Arc::new(waiters);
        let arena = self.build_raw(Some(crate::async_alloc::BuddyWakeHandle::new(
            alloc::sync::Arc::clone(&waiters),
        )))?;
        Ok((arena, waiters))
    }
}

impl<D: crate::dealloc::Dealloc> RawBackedBuddyArenaBuilder<D, crate::arena::Standard> {
    /// Transition to [`AutoSpill`](crate::AutoSpill) mode. Overflow writes
    /// copy to heap, freeing the buddy block.
    ///
    /// Mutually exclusive with
    /// [`hazmat_raw_access()`](Self::hazmat_raw_access) at compile time.
    pub fn auto_spill(self) -> RawBackedBuddyArenaBuilder<D, crate::arena::AutoSpill> {
        RawBackedBuddyArenaBuilder {
            ptr: self.ptr,
            len: self.len,
            hint: self.hint,
            dealloc: self.dealloc,
            config: crate::arena::BuildConfig {
                auto_spill: true,
                ..self.config
            },
            _mode: core::marker::PhantomData,
        }
    }

    /// Build the arena from user-provided memory.
    ///
    /// [`BuddyHint`](crate::BuddyHint) derives the minimum block size and
    /// maximum order from the supplied region. Any tail bytes outside the
    /// final power-of-two buddy geometry are left unused. Raw-backed builders
    /// cannot enable prefault, so `build()` never writes to or otherwise
    /// modifies the caller-provided region.
    pub fn build(self) -> Result<BuddyArena, BuildError> {
        self.build_raw(
            #[cfg(feature = "async-alloc")]
            None,
        )
    }
}

impl<D: crate::dealloc::Dealloc> RawBackedBuddyArenaBuilder<D, crate::arena::AutoSpill> {
    /// Build the arena from user-provided memory with auto-spill enabled.
    pub fn build(self) -> Result<BuddyArena, BuildError> {
        self.build_raw(
            #[cfg(feature = "async-alloc")]
            None,
        )
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl<D: crate::dealloc::Dealloc> RawBackedBuddyArenaBuilder<D, crate::arena::Standard> {
    /// Transition to [`HazmatRaw`](crate::HazmatRaw) mode.
    ///
    /// Mutually exclusive with [`auto_spill()`](Self::auto_spill) at compile
    /// time.
    ///
    /// ```compile_fail
    /// use core::num::NonZeroUsize;
    /// use arena_alligator::{BuddyArena, BuddyHint};
    ///
    /// static mut BLOCK: [u8; 4096] = [0; 4096];
    /// #[allow(static_mut_refs)]
    /// let _ = BuddyArena::from_static(unsafe { &mut BLOCK }, BuddyHint::min_alloc(NonZeroUsize::new(512).unwrap()))
    ///     .auto_spill()
    ///     .hazmat_raw_access();
    /// ```
    pub fn hazmat_raw_access(self) -> RawBackedBuddyArenaBuilder<D, crate::arena::HazmatRaw> {
        RawBackedBuddyArenaBuilder {
            ptr: self.ptr,
            len: self.len,
            hint: self.hint,
            dealloc: self.dealloc,
            config: self.config,
            _mode: core::marker::PhantomData,
        }
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl<D: crate::dealloc::Dealloc> RawBackedBuddyArenaBuilder<D, crate::arena::HazmatRaw> {
    /// Build a raw-access buddy arena from user-provided memory.
    pub fn build(self) -> Result<crate::hazmat::RawBuddyArena, BuildError> {
        self.build_raw(
            #[cfg(feature = "async-alloc")]
            None,
        )
        .map(crate::hazmat::RawBuddyArena)
    }
}

#[cfg(feature = "async-alloc")]
impl<D: crate::dealloc::Dealloc> RawBackedBuddyArenaBuilder<D, crate::arena::Standard> {
    /// Build an async-capable buddy arena using the default per-order notify waiter.
    pub fn build_async(self) -> Result<crate::async_alloc::AsyncBuddyArena, BuildError> {
        let (arena, waiters) = self.build_raw_async_default()?;
        Ok(crate::async_alloc::AsyncBuddyArena::new(arena, waiters))
    }

    /// Build an async-capable buddy arena with a custom waiter policy.
    pub fn build_async_with<W>(
        self,
        waiters: W,
    ) -> Result<crate::async_alloc::AsyncBuddyArena<W>, BuildError>
    where
        W: crate::async_alloc::BuddyWaiter,
    {
        let (arena, waiters) = self.build_raw_async_parts(waiters)?;
        Ok(crate::async_alloc::AsyncBuddyArena::new(arena, waiters))
    }
}

#[cfg(feature = "async-alloc")]
impl<D: crate::dealloc::Dealloc> RawBackedBuddyArenaBuilder<D, crate::arena::AutoSpill> {
    /// Build an async-capable buddy arena with auto-spill enabled.
    pub fn build_async(self) -> Result<crate::async_alloc::AsyncBuddyArena, BuildError> {
        let (arena, waiters) = self.build_raw_async_default()?;
        Ok(crate::async_alloc::AsyncBuddyArena::new(arena, waiters))
    }

    /// Build an async-capable buddy arena with auto-spill and a custom waiter policy.
    pub fn build_async_with<W>(
        self,
        waiters: W,
    ) -> Result<crate::async_alloc::AsyncBuddyArena<W>, BuildError>
    where
        W: crate::async_alloc::BuddyWaiter,
    {
        let (arena, waiters) = self.build_raw_async_parts(waiters)?;
        Ok(crate::async_alloc::AsyncBuddyArena::new(arena, waiters))
    }
}

#[cfg(all(feature = "hazmat-raw-access", feature = "async-alloc"))]
impl<D: crate::dealloc::Dealloc> RawBackedBuddyArenaBuilder<D, crate::arena::HazmatRaw> {
    /// Build an async raw buddy arena with the default waiter.
    pub fn build_async(self) -> Result<crate::hazmat::AsyncRawBuddyArena, BuildError> {
        let (arena, waiters) = self.build_raw_async_default()?;
        Ok(crate::hazmat::AsyncRawBuddyArena::new(
            crate::hazmat::RawBuddyArena(arena),
            waiters,
        ))
    }

    /// Build an async raw buddy arena with a caller-supplied waiter.
    pub fn build_async_with<W>(
        self,
        waiters: W,
    ) -> Result<crate::hazmat::AsyncRawBuddyArena<W>, BuildError>
    where
        W: crate::async_alloc::BuddyWaiter,
    {
        let (arena, waiters) = self.build_raw_async_parts(waiters)?;
        Ok(crate::hazmat::AsyncRawBuddyArena::new(
            crate::hazmat::RawBuddyArena(arena),
            waiters,
        ))
    }
}

/// Builder for [`BuddyArena`].
///
/// The `Mode` parameter controls which build targets are available:
///
/// - [`Standard`](crate::Standard) (default): builds [`BuddyArena`]. Can
///   transition to [`AutoSpill`](crate::AutoSpill) or
///   [`HazmatRaw`](crate::HazmatRaw).
/// - [`AutoSpill`](crate::AutoSpill): builds [`BuddyArena`] with heap
///   overflow fallback.
/// - [`HazmatRaw`](crate::HazmatRaw): builds
///   [`RawBuddyArena`](crate::hazmat::RawBuddyArena) with raw pointer
///   access. Requires `hazmat-raw-access` feature.
///   With the `async-alloc` feature also on, `build_async()` returns an
///   [`AsyncRawBuddyArena`](crate::hazmat::AsyncRawBuddyArena).
pub struct BuddyArenaBuilder<Mode = crate::arena::Standard> {
    geometry: crate::geometry::BuddyGeometry,
    config: crate::arena::BuildConfig,
    _mode: core::marker::PhantomData<Mode>,
}

impl<Mode> BuddyArenaBuilder<Mode> {
    /// Set the initialization policy for allocated buffers.
    ///
    /// Default: [`InitPolicy::Uninit`](crate::InitPolicy::Uninit). When set
    /// to [`InitPolicy::Zero`](crate::InitPolicy::Zero), every call to
    /// [`BuddyArena::allocate()`] writes zeroes across the block before
    /// returning the buffer.
    pub fn init_policy(mut self, policy: crate::arena::InitPolicy) -> Self {
        self.config.init_policy = policy;
        self
    }

    /// Set the page size used for prefaulting.
    ///
    /// Default: [`Auto`](crate::PageSize::Auto) on Unix with the `libc`
    /// feature, [`Unknown`](crate::PageSize::Unknown) otherwise.
    ///
    /// When set to [`Auto`](crate::PageSize::Auto) or
    /// [`Size`](crate::PageSize::Size), [`build()`](Self::build) touches
    /// every page at build time. Use
    /// [`build_unfaulted()`](Self::build_unfaulted) to defer the walk
    /// (e.g. for NUMA placement).
    pub fn page_size(mut self, policy: crate::arena::PageSize) -> Self {
        self.config.page_size = policy;
        self
    }

    fn build_raw(
        self,
        #[cfg(feature = "async-alloc")] waker: Option<crate::async_alloc::BuddyWakeHandle>,
    ) -> Result<BuddyArena, BuildError> {
        let inner = BuddyArenaInner::new_heap_fallible(
            self.geometry,
            self.config.auto_spill,
            self.config.init_policy,
            None,
            #[cfg(feature = "async-alloc")]
            waker,
        )?;

        Ok(BuddyArena {
            inner: Arc::new(inner),
        })
    }

    fn build_buddy(self) -> Result<BuddyArena, BuildError> {
        let page_size = self.config.page_size.resolve();
        let arena = self.build_raw(
            #[cfg(feature = "async-alloc")]
            None,
        )?;
        if let Some(ps) = page_size {
            crate::arena::prefault_region(arena.inner.ptr, arena.inner.total_size, ps);
        }
        Ok(arena)
    }

    fn build_buddy_unfaulted(self) -> Result<crate::arena::Unfaulted<BuddyArena>, BuildError> {
        let page_size = self.config.page_size.resolve();
        let arena = self.build_raw(
            #[cfg(feature = "async-alloc")]
            None,
        )?;
        let total_size = arena.inner.total_size;
        Ok(crate::arena::Unfaulted::new(
            arena.inner.ptr,
            total_size,
            page_size,
            arena,
        ))
    }

    #[cfg(feature = "async-alloc")]
    fn build_buddy_async_parts<W>(
        self,
        waiters: W,
    ) -> Result<(BuddyArena, alloc::sync::Arc<W>), BuildError>
    where
        W: crate::async_alloc::BuddyWaiter,
    {
        let page_size = self.config.page_size.resolve();
        let waiters = alloc::sync::Arc::new(waiters);
        let arena = self.build_raw(Some(crate::async_alloc::BuddyWakeHandle::new(
            alloc::sync::Arc::clone(&waiters),
        )))?;

        if let Some(ps) = page_size {
            crate::arena::prefault_region(arena.inner.ptr, arena.inner.total_size, ps);
        }

        Ok((arena, waiters))
    }
}

impl BuddyArenaBuilder<crate::arena::Standard> {
    /// Transition to [`AutoSpill`](crate::AutoSpill) mode. Overflow writes
    /// copy to heap, freeing the buddy block.
    ///
    /// Mutually exclusive with
    /// [`hazmat_raw_access()`](Self::hazmat_raw_access) at compile time.
    pub fn auto_spill(self) -> BuddyArenaBuilder<crate::arena::AutoSpill> {
        BuddyArenaBuilder {
            geometry: self.geometry,
            config: crate::arena::BuildConfig {
                auto_spill: true,
                ..self.config
            },
            _mode: core::marker::PhantomData,
        }
    }

    /// Build the buddy arena, prefaulting pages if a page size is configured.
    pub fn build(self) -> Result<BuddyArena, BuildError> {
        self.build_buddy()
    }

    /// Build the arena without prefaulting. Returns an
    /// [`Unfaulted`](crate::Unfaulted) wrapper.
    ///
    /// See [`Unfaulted`](crate::Unfaulted) for the three consumption
    /// paths: explicit fault, demand-fault, or direct allocate.
    pub fn build_unfaulted(self) -> Result<crate::arena::Unfaulted<BuddyArena>, BuildError> {
        self.build_buddy_unfaulted()
    }
}

impl BuddyArenaBuilder<crate::arena::AutoSpill> {
    /// Build the buddy arena, prefaulting pages if a page size is configured.
    pub fn build(self) -> Result<BuddyArena, BuildError> {
        self.build_buddy()
    }

    /// Build the arena without prefaulting. Returns an
    /// [`Unfaulted`](crate::Unfaulted) wrapper.
    pub fn build_unfaulted(self) -> Result<crate::arena::Unfaulted<BuddyArena>, BuildError> {
        self.build_buddy_unfaulted()
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl BuddyArenaBuilder<crate::arena::Standard> {
    /// Transition to [`HazmatRaw`](crate::HazmatRaw) mode.
    ///
    /// Mutually exclusive with [`auto_spill()`](Self::auto_spill) at compile
    /// time.
    pub fn hazmat_raw_access(self) -> BuddyArenaBuilder<crate::arena::HazmatRaw> {
        BuddyArenaBuilder {
            geometry: self.geometry,
            config: self.config,
            _mode: core::marker::PhantomData,
        }
    }
}

#[cfg(feature = "hazmat-raw-access")]
impl BuddyArenaBuilder<crate::arena::HazmatRaw> {
    /// Build the buddy arena, prefaulting pages if a page size is configured.
    pub fn build(self) -> Result<crate::hazmat::RawBuddyArena, BuildError> {
        self.build_buddy().map(crate::hazmat::RawBuddyArena)
    }

    /// Build the arena without prefaulting.
    pub fn build_unfaulted(
        self,
    ) -> Result<crate::arena::Unfaulted<crate::hazmat::RawBuddyArena>, BuildError> {
        let page_size = self.config.page_size.resolve();
        let arena = self.build_raw(
            #[cfg(feature = "async-alloc")]
            None,
        )?;
        let total_size = arena.inner.total_size;
        Ok(crate::arena::Unfaulted::new(
            arena.inner.ptr,
            total_size,
            page_size,
            crate::hazmat::RawBuddyArena(arena),
        ))
    }
}

#[cfg(feature = "async-alloc")]
impl BuddyArenaBuilder<crate::arena::Standard> {
    /// Build an async-capable buddy arena using the default per-order notify waiter.
    pub fn build_async(self) -> Result<crate::async_alloc::AsyncBuddyArena, BuildError> {
        let max_order = self.geometry.max_order();
        self.build_async_with(crate::async_alloc::NotifyWaiters::new(max_order + 1))
    }

    /// Build an async-capable buddy arena with a custom waiter policy.
    pub fn build_async_with<W>(
        self,
        waiters: W,
    ) -> Result<crate::async_alloc::AsyncBuddyArena<W>, BuildError>
    where
        W: crate::async_alloc::BuddyWaiter,
    {
        let (arena, waiters) = self.build_buddy_async_parts(waiters)?;
        Ok(crate::async_alloc::AsyncBuddyArena::new(arena, waiters))
    }
}

#[cfg(feature = "async-alloc")]
impl BuddyArenaBuilder<crate::arena::AutoSpill> {
    /// Build an async-capable buddy arena using the default per-order notify waiter.
    pub fn build_async(self) -> Result<crate::async_alloc::AsyncBuddyArena, BuildError> {
        let max_order = self.geometry.max_order();
        self.build_async_with(crate::async_alloc::NotifyWaiters::new(max_order + 1))
    }

    /// Build an async-capable buddy arena with a custom waiter policy.
    pub fn build_async_with<W>(
        self,
        waiters: W,
    ) -> Result<crate::async_alloc::AsyncBuddyArena<W>, BuildError>
    where
        W: crate::async_alloc::BuddyWaiter,
    {
        let (arena, waiters) = self.build_buddy_async_parts(waiters)?;
        Ok(crate::async_alloc::AsyncBuddyArena::new(arena, waiters))
    }
}

#[cfg(all(feature = "hazmat-raw-access", feature = "async-alloc"))]
impl BuddyArenaBuilder<crate::arena::HazmatRaw> {
    /// Build an async raw buddy arena with the default waiter.
    pub fn build_async(self) -> Result<crate::hazmat::AsyncRawBuddyArena, BuildError> {
        let max_order = self.geometry.max_order();
        self.build_async_with(crate::async_alloc::NotifyWaiters::new(max_order + 1))
    }

    /// Build an async raw buddy arena with a waiter that the caller supplies.
    pub fn build_async_with<W>(
        self,
        waiters: W,
    ) -> Result<crate::hazmat::AsyncRawBuddyArena<W>, BuildError>
    where
        W: crate::async_alloc::BuddyWaiter,
    {
        let (arena, waiters) = self.build_buddy_async_parts(waiters)?;
        Ok(crate::hazmat::AsyncRawBuddyArena::new(
            crate::hazmat::RawBuddyArena(arena),
            waiters,
        ))
    }
}

impl BuddyArenaInner {
    /// Allocate a buddy backing ring on the heap using a fallible path
    /// (returning `Err(BuildError::OutOfMemory)` on null instead of aborting).
    fn alloc_bitmaps(
        geometry: crate::geometry::BuddyGeometry,
        init_policy: crate::arena::InitPolicy,
    ) -> Result<(Box<[AtomicBitmap]>, Option<AtomicBitmap>), BuildError> {
        let max_order = geometry.max_order();
        let mut free_bitmaps = Vec::new();
        free_bitmaps
            .try_reserve_exact(max_order + 1)
            .map_err(|_| BuildError::OutOfMemory)?;
        for order in 0..=max_order {
            let block_count = blocks_at_order(max_order, order);
            free_bitmaps.push(AtomicBitmap::try_new_empty(block_count)?);
        }
        free_bitmaps[max_order].free(0);

        let order0_count = blocks_at_order(max_order, 0);
        let zeroed_bitmap = match init_policy {
            crate::arena::InitPolicy::Zero => Some(AtomicBitmap::try_new_empty(order0_count)?),
            crate::arena::InitPolicy::Uninit => None,
        };
        debug_assert_eq!(free_bitmaps.len(), free_bitmaps.capacity());
        Ok((free_bitmaps.into_boxed_slice(), zeroed_bitmap))
    }

    pub(crate) fn new_heap_fallible(
        geometry: crate::geometry::BuddyGeometry,
        auto_spill: bool,
        init_policy: crate::arena::InitPolicy,
        page_size: Option<usize>,
        #[cfg(feature = "async-alloc")] waker: Option<crate::async_alloc::BuddyWakeHandle>,
    ) -> Result<Self, BuildError> {
        let total_size = geometry.total_size();
        let alignment = geometry.alignment();
        let layout =
            Layout::from_size_align(total_size, alignment).map_err(|_| BuildError::SizeOverflow)?;

        // Allocate metadata before acquiring/prefaulting the backing slab so
        // metadata OOM fails cleanly without aborting or faulting backing pages.
        let (free_bitmaps, zeroed_bitmap) = Self::alloc_bitmaps(geometry, init_policy)?;
        let dealloc =
            crate::dealloc::ErasedDealloc::try_new(crate::dealloc::HeapDealloc::new(layout))
                .map_err(|_| BuildError::OutOfMemory)?;

        // SAFETY: layout has non-zero size and valid power-of-two alignment.
        let ptr = unsafe { alloc::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(BuildError::OutOfMemory);
        }

        if let Some(ps) = page_size {
            crate::arena::prefault_region(ptr, total_size, ps);
        }

        let max_order = geometry.max_order();
        Ok(Self {
            ptr,
            total_size,
            dealloc_len: total_size,
            min_block_size: geometry.min_block_size(),
            max_order,
            free_bitmaps,
            nonempty_orders: AtomicUsize::new(1usize << max_order),
            in_flight_mutations: AtomicUsize::new(0),
            mutation_seq: AtomicUsize::new(0),
            auto_spill,
            cap_capacity: geometry.cap_capacity(),
            init_policy,
            metrics: MetricsState::new(total_size),
            zeroed_bitmap,
            meta: None,
            dealloc,
            #[cfg(feature = "async-alloc")]
            wake_handle: waker,
            #[cfg(feature = "async-alloc")]
            waiting: AtomicUsize::new(0),
        })
    }

    /// Construct a buddy backing ring from caller-provisioned memory.
    ///
    /// Never prefaults caller memory. If metadata allocation fails, releases
    /// `ptr..ptr+dealloc_len` via `dealloc` before returning `Err`.
    ///
    /// # Safety
    ///
    /// Caller guarantees `ptr..ptr+dealloc_len` is valid, exclusively owned,
    /// satisfies `geometry.alignment()`, has `dealloc_len >= geometry.total_size()`,
    /// and matches `dealloc`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn new_raw_erased(
        ptr: *mut u8,
        dealloc_len: usize,
        geometry: crate::geometry::BuddyGeometry,
        auto_spill: bool,
        init_policy: crate::arena::InitPolicy,
        dealloc: crate::dealloc::ErasedDealloc,
        meta: Option<Box<dyn core::any::Any + Send + Sync>>,
        #[cfg(feature = "async-alloc")] waker: Option<crate::async_alloc::BuddyWakeHandle>,
    ) -> Result<Self, BuildError> {
        let total_size = geometry.total_size();
        let min_block_size = geometry.min_block_size();
        let max_order = geometry.max_order();

        let (free_bitmaps, zeroed_bitmap) = match Self::alloc_bitmaps(geometry, init_policy) {
            Ok(pair) => pair,
            Err(err) => {
                drop(meta);
                // SAFETY: caller transferred ownership of `ptr..ptr+dealloc_len`
                // and `dealloc`; release it rather than leaking on metadata OOM.
                unsafe { dealloc.dealloc(ptr, dealloc_len) };
                return Err(err);
            }
        };

        Ok(Self {
            ptr,
            total_size,
            dealloc_len,
            min_block_size,
            max_order,
            free_bitmaps,
            nonempty_orders: AtomicUsize::new(1usize << max_order),
            in_flight_mutations: AtomicUsize::new(0),
            mutation_seq: AtomicUsize::new(0),
            auto_spill,
            cap_capacity: geometry.cap_capacity(),
            init_policy,
            metrics: MetricsState::new(total_size),
            zeroed_bitmap,
            meta,
            dealloc,
            #[cfg(feature = "async-alloc")]
            wake_handle: waker,
            #[cfg(feature = "async-alloc")]
            waiting: AtomicUsize::new(0),
        })
    }

    pub(crate) fn block_size(&self, order: usize) -> usize {
        self.min_block_size << order
    }

    pub(crate) fn order_for_request(&self, len: usize) -> Option<usize> {
        // checked: len > usize::MAX/2 would panic in debug and wrap to 0 in
        // release, and the wrapped 0 slips past the total_size guard.
        let size = len.max(self.min_block_size).checked_next_power_of_two()?;
        if size > self.total_size {
            return None;
        }
        Some(size.trailing_zeros() as usize - self.min_block_size.trailing_zeros() as usize)
    }

    /// Claim a free block of order `>= target_order` using the summary bitmask
    /// with full-scan fallback.
    #[inline]
    pub(crate) fn mutation_snapshot(&self) -> (bool, usize) {
        let seq = self.mutation_seq.load(Ordering::Acquire);
        let in_flight = self.in_flight_mutations.load(Ordering::Acquire) > 0;
        (in_flight, seq)
    }

    /// Claim and split a block of at least `target_order`, tracking
    /// `in_flight_mutations` only when a multi-order split is needed (exact-fit
    /// allocations incur zero extra atomic RMWs).
    pub(crate) fn claim_and_split_tracked(
        &self,
        target_order: usize,
    ) -> Option<(usize, usize, usize)> {
        if let Some(block_idx) = self.free_bitmaps[target_order].try_alloc() {
            self.maybe_clear_summary(target_order);
            return Some((target_order, block_idx, 0));
        }
        let _guard = InFlightGuard::enter(&self.in_flight_mutations, &self.mutation_seq);
        let (order, block_idx) = self.try_claim_block(target_order)?;
        Some(self.split_down_raw(order, block_idx, target_order))
    }

    pub(crate) fn try_claim_block(&self, target_order: usize) -> Option<(usize, usize)> {
        let summary = self.nonempty_orders.load(Ordering::Acquire);
        self.try_claim_from_orders(target_order, Some(summary))
            .or_else(|| self.try_claim_from_orders(target_order, None))
    }

    fn try_claim_from_orders(
        &self,
        target_order: usize,
        summary: Option<usize>,
    ) -> Option<(usize, usize)> {
        for order in target_order..=self.max_order {
            if let Some(bits) = summary
                && bits & (1usize << order) == 0
            {
                continue;
            }
            if let Some(block_idx) = self.free_bitmaps[order].try_alloc() {
                self.maybe_clear_summary(order);
                return Some((order, block_idx));
            }
        }
        None
    }

    /// Split a claimed block down to `target_order`, returning
    /// `(final_order, final_block_idx, split_steps)`.
    pub(crate) fn split_down_raw(
        &self,
        mut order: usize,
        mut block_idx: usize,
        target_order: usize,
    ) -> (usize, usize, usize) {
        let mut split_steps = 0usize;
        while order > target_order {
            let child_order = order - 1;
            let left_child = block_idx * 2;
            let right_child = left_child + 1;

            self.mark_nonempty(child_order);
            self.free_bitmaps[child_order].free(right_child);

            order = child_order;
            block_idx = left_child;
            split_steps += 1;
        }
        (order, block_idx, split_steps)
    }

    /// Zero a freshly claimed buddy block if `InitPolicy::Zero` is enabled and
    /// any of its order-0 sub-blocks has never been return-scrubbed.
    ///
    /// # Safety
    ///
    /// Caller must exclusively own `(order, block_idx)`.
    pub(crate) unsafe fn zero_if_cold(&self, order: usize, block_idx: usize) {
        if self.init_policy == crate::arena::InitPolicy::Zero
            && let Some(ref zeroed_bm) = self.zeroed_bitmap
        {
            let order0_start = block_idx * (1 << order);
            let order0_end = order0_start + (1 << order);
            if !zeroed_bm.all_set_in_range(order0_start, order0_end) {
                let block_size = self.block_size(order);
                let offset = block_idx * block_size;
                // SAFETY: caller exclusively owns this block; `offset + block_size <= total_size`.
                unsafe {
                    crate::arena::zeroize_region(self.ptr.add(offset), block_size);
                }
            }
        }
    }

    /// Scrub a block on return if `InitPolicy::Zero` is enabled.
    ///
    /// # Safety
    ///
    /// Caller must exclusively own `(order, block_idx)` and must call this
    /// before releasing the block back into `free_bitmaps`.
    pub(crate) unsafe fn scrub_on_release(&self, order: usize, block_idx: usize) {
        if self.init_policy == crate::arena::InitPolicy::Zero {
            let block_size = self.block_size(order);
            let offset = block_idx * block_size;
            // SAFETY: block is exclusively owned (not yet freed). ptr+offset is valid.
            unsafe {
                crate::arena::zeroize_region(self.ptr.add(offset), block_size);
            }
            if let Some(ref zeroed_bm) = self.zeroed_bitmap {
                let order0_start = block_idx * (1 << order);
                let order0_end = order0_start + (1 << order);
                zeroed_bm.set_range(order0_start, order0_end);
            }
        }
    }

    /// Publish `(order, block_idx)` back into `free_bitmaps` and coalesce with
    /// free buddies upward, returning `(highest_order, coalesce_steps)`.
    pub(crate) fn free_and_coalesce(
        &self,
        mut order: usize,
        mut block_idx: usize,
    ) -> (usize, usize) {
        let mut coalesces = 0usize;
        let mut _in_flight: Option<InFlightGuard<'_>> = None;
        loop {
            if order == self.max_order {
                self.mark_nonempty(order);
                self.free_bitmaps[order].free(block_idx);
                break;
            }
            let bitmap = &self.free_bitmaps[order];
            if !bitmap.try_claim_exact(block_idx ^ 1) {
                self.mark_nonempty(order);
                bitmap.free(block_idx);
                // A free of the buddy can publish its block between the claim
                // attempt above and this publish. Then the two blocks are
                // free and not merged. The thread that publishes last finds
                // the two bits set here. One thread takes the pair back and
                // continues the merge.
                if !bitmap.try_claim_pair(block_idx) {
                    break;
                }
            }
            if _in_flight.is_none() {
                _in_flight = Some(InFlightGuard::enter(
                    &self.in_flight_mutations,
                    &self.mutation_seq,
                ));
            }
            self.maybe_clear_summary(order);
            block_idx /= 2;
            order += 1;
            coalesces += 1;
        }
        (order, coalesces)
    }

    pub(crate) fn release_block(&self, order: usize, block_idx: usize) {
        // SAFETY: caller exclusively owns `(order, block_idx)` until
        // `free_and_coalesce` publishes it below.
        unsafe { self.scrub_on_release(order, block_idx) };
        let (final_order, coalesces) = self.free_and_coalesce(order, block_idx);
        if coalesces > 0 {
            self.metrics.record_coalesces(coalesces);
        }
        #[cfg(feature = "async-alloc")]
        if let Some(wake_handle) = &self.wake_handle {
            crate::async_alloc::wake_containing_secondary_panic(|| {
                wake_handle.wake(final_order);
            });
        }
        #[cfg(not(feature = "async-alloc"))]
        let _ = final_order;
    }

    /// Sets the summary bit of `order`. The caller publishes a block of that
    /// order after this call.
    ///
    /// Most calls find the bit set. The load makes such a call a read, so
    /// threads that free or split at one order do not all write the summary
    /// word. A clear between the load and the publish has the same result as
    /// a clear between a write and the publish: the block is free and the bit
    /// is clear. The word is a hint for that reason, and an allocation that
    /// finds no block through it does a full scan.
    #[inline]
    fn mark_nonempty(&self, order: usize) {
        let bit = 1usize << order;
        if self.nonempty_orders.load(Ordering::Relaxed) & bit == 0 {
            self.nonempty_orders.fetch_or(bit, Ordering::Release);
        }
    }

    fn maybe_clear_summary(&self, order: usize) {
        if !self.free_bitmaps[order].any_free() {
            self.nonempty_orders
                .fetch_and(!(1usize << order), Ordering::AcqRel);
        }
    }

    pub(crate) fn largest_free_block(&self) -> usize {
        for order in (0..=self.max_order).rev() {
            if self.free_bitmaps[order].any_free() {
                return self.block_size(order);
            }
        }
        0
    }

    #[inline]
    pub(crate) fn ring_meta<M: 'static>(&self) -> Option<&M> {
        self.meta.as_deref()?.downcast_ref::<M>()
    }
}

fn blocks_at_order(max_order: usize, order: usize) -> usize {
    1usize << (max_order - order)
}

#[cfg(test)]
mod tests {
    use alloc::vec;

    use super::*;
    use crate::geometry::BuddyGeometry;

    fn geo(total: usize, min_block: usize) -> BuddyGeometry {
        BuddyGeometry::exact(
            NonZeroUsize::new(total).unwrap(),
            NonZeroUsize::new(min_block).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn build_basic_buddy_arena() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        assert_eq!(arena.total_size(), 4096);
        assert_eq!(arena.min_block_size(), 512);
        assert_eq!(arena.max_order(), 3);
        assert_eq!(arena.nonempty_orders(), 1 << 3);
        assert!(!arena.auto_spill_enabled());
    }

    #[test]
    fn blocks_at_order_derivation() {
        assert_eq!(blocks_at_order(3, 3), 1);
        assert_eq!(blocks_at_order(3, 2), 2);
        assert_eq!(blocks_at_order(3, 1), 4);
        assert_eq!(blocks_at_order(3, 0), 8);
    }

    #[test]
    fn initial_free_state_has_one_max_order_block() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        for order in 0..arena.max_order() {
            assert_eq!(arena.free_block_count(order), 0);
            assert!(!arena.is_block_free(order, 0));
        }

        assert_eq!(arena.nonempty_orders(), 1 << arena.max_order());
        assert_eq!(arena.free_block_count(arena.max_order()), 1);
        assert!(arena.is_block_free(arena.max_order(), 0));
    }

    #[test]
    fn allocate_rounds_up_request_size() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        let buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        assert_eq!(buf.capacity(), 1024);
    }

    #[test]
    fn allocate_exhausts_large_block() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        let _buf = arena.allocate(NonZeroUsize::new(4096).unwrap()).unwrap();
        assert_eq!(
            arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap_err(),
            AllocError::ArenaFull
        );
    }

    #[test]
    fn allocate_oversized_request_too_large() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        assert_eq!(
            arena
                .allocate(NonZeroUsize::new(8192).unwrap())
                .unwrap_err(),
            AllocError::RequestTooLarge
        );
    }

    /// A request beyond the largest representable power of two must fail
    /// cleanly. The unchecked `next_power_of_two` panicked in debug and
    /// wrapped to 0 in release, and the wrapped 0 slipped past the
    /// total_size guard into a bogus order.
    #[test]
    fn allocate_len_overflowing_power_of_two_is_too_large() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        assert_eq!(
            arena
                .allocate(NonZeroUsize::new(usize::MAX / 2 + 2).unwrap())
                .unwrap_err(),
            AllocError::RequestTooLarge
        );
        assert_eq!(
            arena
                .allocate(NonZeroUsize::new(usize::MAX).unwrap())
                .unwrap_err(),
            AllocError::RequestTooLarge
        );
    }

    #[test]
    fn split_path_publishes_sibling_blocks() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        let _buf = arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap();
        assert!(arena.is_block_free(2, 1));
        assert!(arena.is_block_free(1, 1));
        assert!(arena.is_block_free(0, 1));
    }

    #[test]
    fn coalesce_path_restores_top_block() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        let buf = arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap();
        drop(buf);
        assert_eq!(arena.free_block_count(arena.max_order()), 1);
        assert!(arena.is_block_free(arena.max_order(), 0));
    }

    #[test]
    fn metrics_track_allocate_free_and_failure() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();

        let initial = arena.metrics();
        assert_eq!(initial.bytes_reserved, 4096);
        assert_eq!(initial.bytes_live, 0);

        let buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        let after_alloc = arena.metrics();
        assert_eq!(after_alloc.allocations_ok, 1);
        assert_eq!(after_alloc.allocations_failed, 0);
        assert_eq!(after_alloc.bytes_live, 1024);

        let other = arena.allocate(NonZeroUsize::new(2048).unwrap()).unwrap();
        assert_eq!(
            arena
                .allocate(NonZeroUsize::new(2048).unwrap())
                .unwrap_err(),
            AllocError::ArenaFull
        );
        let after_fail = arena.metrics();
        assert_eq!(after_fail.allocations_failed, 1);
        assert_eq!(after_fail.bytes_live, 3072);

        drop(buf);
        let after_free = arena.metrics();
        assert_eq!(after_free.frees, 1);
        assert_eq!(after_free.bytes_live, 2048);
        drop(other);
    }

    #[test]
    fn metrics_track_splits_and_largest_free_block() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();

        let initial = arena.metrics();
        assert_eq!(initial.splits, 0);
        assert_eq!(initial.coalesces, 0);
        assert_eq!(initial.largest_free_block, 4096);

        let buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        let after_split = arena.metrics();
        assert_eq!(after_split.splits, 2);
        assert_eq!(after_split.coalesces, 0);
        assert_eq!(after_split.largest_free_block, 2048);

        drop(buf);
        let after_free = arena.metrics();
        assert_eq!(after_free.coalesces, 2);
        assert_eq!(after_free.largest_free_block, 4096);
    }

    #[test]
    fn metrics_track_partial_coalesce() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();

        let left = arena.allocate(NonZeroUsize::new(2048).unwrap()).unwrap();
        let right = arena.allocate(NonZeroUsize::new(2048).unwrap()).unwrap();
        let full = arena.metrics();
        assert_eq!(full.largest_free_block, 0);

        drop(left);
        let half_free = arena.metrics();
        assert_eq!(half_free.coalesces, 0);
        assert_eq!(half_free.largest_free_block, 2048);

        drop(right);
        let fully_free = arena.metrics();
        assert_eq!(fully_free.coalesces, 1);
        assert_eq!(fully_free.largest_free_block, 4096);
    }

    #[test]
    fn build_unfaulted_then_fault_pages() {
        let unfaulted = BuddyArena::builder(geo(4096, 512))
            .page_size(crate::arena::PageSize::Size(
                NonZeroUsize::new(4096).unwrap(),
            ))
            .build_unfaulted()
            .unwrap();
        let arena = unfaulted.fault_pages();
        assert_eq!(arena.total_size(), 4096);
        let _buf = arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap();
    }

    #[test]
    fn build_unfaulted_into_inner() {
        let unfaulted = BuddyArena::builder(geo(4096, 512))
            .page_size(crate::arena::PageSize::Unknown)
            .build_unfaulted()
            .unwrap();
        let arena = unfaulted.into_inner();
        assert_eq!(arena.total_size(), 4096);
        let _buf = arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap();
    }

    #[test]
    fn init_policy_zero_fills_block() {
        use bytes::BufMut;

        let arena = BuddyArena::builder(geo(1024, 1024))
            .init_policy(crate::arena::InitPolicy::Zero)
            .page_size(crate::arena::PageSize::Unknown)
            .build()
            .unwrap();

        // Write non-zero data, freeze, drop to return the block.
        let mut buf = arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap();
        buf.put_slice(&[0xAB; 512]);
        let bytes = buf.freeze();
        drop(bytes);

        // Re-allocate; zero policy should have cleared it.
        let buf = arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap();
        let block = unsafe { core::slice::from_raw_parts(buf.ptr.add(buf.offset), 1024) };
        assert!(block.iter().all(|&b| b == 0), "block should be zeroed");
    }

    #[test]
    fn nearest_caps_capacity_to_requested() {
        let geo = BuddyGeometry::nearest(
            NonZeroUsize::new(4096).unwrap(),
            NonZeroUsize::new(512).unwrap(),
        )
        .unwrap();
        let arena = BuddyArena::builder(geo).build().unwrap();
        let buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        assert_eq!(buf.capacity(), 700);
    }

    #[test]
    fn exact_exposes_full_block_capacity() {
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        let buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        assert_eq!(buf.capacity(), 1024);
    }

    #[test]
    fn nearest_write_up_to_requested_then_full() {
        use bytes::BufMut;
        let geo = BuddyGeometry::nearest(
            NonZeroUsize::new(4096).unwrap(),
            NonZeroUsize::new(512).unwrap(),
        )
        .unwrap();
        let arena = BuddyArena::builder(geo).build().unwrap();
        let mut buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        buf.put_slice(&vec![0xAB; 700]);
        assert_eq!(buf.len(), 700);
        assert_eq!(buf.remaining_mut(), 0);
    }

    #[test]
    fn exact_write_up_to_full_block() {
        use bytes::BufMut;
        let arena = BuddyArena::builder(geo(4096, 512)).build().unwrap();
        let mut buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        buf.put_slice(&vec![0xAB; 1024]);
        assert_eq!(buf.len(), 1024);
        assert_eq!(buf.remaining_mut(), 0);
    }

    #[test]
    fn nearest_metrics_reflect_block_size() {
        let geo = BuddyGeometry::nearest(
            NonZeroUsize::new(4096).unwrap(),
            NonZeroUsize::new(512).unwrap(),
        )
        .unwrap();
        let arena = BuddyArena::builder(geo).build().unwrap();
        let _buf = arena.allocate(NonZeroUsize::new(700).unwrap()).unwrap();
        let m = arena.metrics();
        assert_eq!(m.bytes_live, 1024);
    }

    #[test]
    fn zero_policy_zeroes_on_return() {
        use bytes::BufMut;

        let arena = BuddyArena::builder(geo(4096, 512))
            .init_policy(crate::arena::InitPolicy::Zero)
            .page_size(crate::arena::PageSize::Unknown)
            .build()
            .unwrap();

        let mut buf = arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap();
        buf.put_slice(&[0xAB; 512]);
        let bytes = buf.freeze();
        drop(bytes);

        let buf = arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap();
        let block = unsafe { core::slice::from_raw_parts(buf.ptr.add(buf.offset), 512) };
        assert!(
            block.iter().all(|&b| b == 0),
            "block should be zeroed from return path"
        );
    }

    #[test]
    fn zero_policy_higher_order_checks_order0_bits() {
        let arena = BuddyArena::builder(geo(4096, 512))
            .init_policy(crate::arena::InitPolicy::Zero)
            .page_size(crate::arena::PageSize::Unknown)
            .build()
            .unwrap();

        // Allocate min-block, return it (zeroes + sets 1 order-0 bit)
        let buf = arena.allocate(NonZeroUsize::new(512).unwrap()).unwrap();
        drop(buf);

        // Allocate a larger block that spans multiple order-0 regions.
        // Some order-0 bits are set (returned), some are not (cold from split siblings).
        // The alloc path should zeroize because not all bits are set.
        let buf = arena.allocate(NonZeroUsize::new(4096).unwrap()).unwrap();
        let block = unsafe { core::slice::from_raw_parts(buf.ptr.add(buf.offset), 4096) };
        assert!(block.iter().all(|&b| b == 0), "block should be zeroed");
    }
}

/// Models of the buddy merge in `release_block`. The models run the
/// production free path on a real arena.
#[cfg(all(test, loom))]
mod loom_tests {
    use alloc::vec;

    use loom::thread;

    use super::*;
    use crate::arena::PageSize;
    use crate::geometry::BuddyGeometry;

    const MIN_BLOCK: usize = 16;

    /// A block as its order and its index in that order.
    type Block = (usize, usize);

    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn arena(max_order: usize) -> BuddyArena {
        let geometry = BuddyGeometry::exact(nz(MIN_BLOCK << max_order), nz(MIN_BLOCK)).unwrap();
        BuddyArena::builder(geometry)
            .page_size(PageSize::Unknown)
            .build()
            .unwrap()
    }

    /// Takes a block of order `target` with the bitmap and summary steps of
    /// `BuddyArena::allocate`, without a buffer.
    fn take(arena: &BuddyArena, target: usize) -> Option<Block> {
        let (order, block_idx) = arena
            .try_allocate_from_summary(target)
            .or_else(|| arena.try_allocate_from_full_scan(target))?;
        Some(arena.split_down(order, block_idx, target))
    }

    fn release(arena: &BuddyArena, block: Block) {
        arena.inner.release_block(block.0, block.1);
    }

    fn spawn_release(arena: &BuddyArena, block: Block) -> thread::JoinHandle<()> {
        let arena = arena.clone();
        thread::spawn(move || release(&arena, block))
    }

    /// Asserts that the arena is one free block again. Each minimum block must
    /// be in exactly one free block, no two buddies may both be free, and an
    /// allocation of the whole arena must succeed. Call it only when no
    /// thread is in `release_block`.
    fn assert_whole_arena_allocates(arena: &BuddyArena) {
        let max_order = arena.max_order();
        let units = 1usize << max_order;
        let mut owners = vec![0u8; units];
        for order in 0..=max_order {
            for block_idx in 0..(units >> order) {
                if arena.is_block_free(order, block_idx) {
                    for owner in &mut owners[(block_idx << order)..((block_idx + 1) << order)] {
                        *owner += 1;
                    }
                }
            }
        }
        assert!(
            owners.iter().all(|&count| count == 1),
            "free blocks that cover each minimum block: {owners:?}"
        );
        for order in 0..max_order {
            for left in (0..(units >> order)).step_by(2) {
                assert!(
                    !(arena.is_block_free(order, left) && arena.is_block_free(order, left + 1)),
                    "order {order}: buddies {left} and {} are free and not merged",
                    left + 1
                );
            }
        }
        assert!(
            arena.allocate(nz(MIN_BLOCK << max_order)).is_ok(),
            "no block is in use, but an allocation of the whole arena fails"
        );
    }

    /// Two threads drop the two buffers of a 2-block arena at the same time.
    /// After that the two blocks are merged, and an allocation of the whole
    /// arena succeeds.
    #[test]
    fn loom_merge_two_buffers_dropped_together() {
        loom::model(|| {
            let arena = arena(1);
            let x = arena.allocate(nz(MIN_BLOCK)).unwrap();
            let y = arena.allocate(nz(MIN_BLOCK)).unwrap();
            let t1 = thread::spawn(move || drop(x));
            let t2 = thread::spawn(move || drop(y));
            t1.join().unwrap();
            t2.join().unwrap();
            assert_whole_arena_allocates(&arena);
        });
    }

    /// One thread frees a block. A second thread allocates a minimum block,
    /// which can be the buddy or a part of the merged block, and frees it
    /// again. After the two threads, the arena is one free block.
    #[test]
    fn loom_merge_free_vs_alloc_then_free_of_buddy() {
        loom::model(|| {
            let arena = arena(1);
            let x = take(&arena, 0).unwrap();
            let t1 = spawn_release(&arena, x);
            let t2 = {
                let arena = arena.clone();
                thread::spawn(move || {
                    if let Some(block) = take(&arena, 0) {
                        release(&arena, block);
                    }
                })
            };
            t1.join().unwrap();
            t2.join().unwrap();
            assert_whole_arena_allocates(&arena);
        });
    }

    /// One thread frees an order 0 block. Its merge at order 0 makes an order
    /// 1 block, which meets a free of its order 1 buddy by a second thread.
    /// After the two threads, the arena is one free block.
    #[test]
    fn loom_merge_two_level_merge_vs_free_of_upper_buddy() {
        loom::model(|| {
            let arena = arena(2);
            let low = take(&arena, 0).unwrap();
            let high = take(&arena, 1).unwrap();
            assert_eq!((low, high), ((0, 0), (1, 1)));
            assert!(arena.is_block_free(0, 1));
            let t1 = spawn_release(&arena, low);
            let t2 = spawn_release(&arena, high);
            t1.join().unwrap();
            t2.join().unwrap();
            assert_whole_arena_allocates(&arena);
        });
    }

    /// Three threads free two order 0 buddies and the order 1 buddy of their
    /// parent. After the three threads, the arena is one free block. The
    /// search uses a preemption bound of 3 to keep the run short.
    #[test]
    fn loom_merge_three_frees_across_two_levels() {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(3);
        builder.check(|| {
            let arena = arena(2);
            let left = take(&arena, 0).unwrap();
            let right = take(&arena, 0).unwrap();
            let high = take(&arena, 1).unwrap();
            assert_eq!((left, right, high), ((0, 0), (0, 1), (1, 1)));
            let t1 = spawn_release(&arena, left);
            let t2 = spawn_release(&arena, right);
            let t3 = spawn_release(&arena, high);
            t1.join().unwrap();
            t2.join().unwrap();
            t3.join().unwrap();
            assert_whole_arena_allocates(&arena);
        });
    }
}
