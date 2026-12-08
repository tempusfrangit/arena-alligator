//! Custom ring provisioning callback types (`RingSpec`, `RingRegion`).

use core::any::{Any, TypeId};
use core::ptr::NonNull;

use alloc::boxed::Box;
use alloc::sync::Arc;

use crate::dealloc::{Dealloc, ErasedDealloc, try_box};
use crate::error::BuildError;

/// Geometry and alignment requirements passed to a custom ring provisioning
/// callback when allocating an elastic ring.
///
/// A custom provider may be called more than once for the same `ring_index`
/// over the arena's lifetime whenever a ring quiesces, finishes deallocating,
/// and is later re-provisioned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct RingSpec {
    /// Zero-based ring index (`0..max_rings`).
    pub ring_index: usize,
    /// Number of slots (fixed elastic arena) or minimum-order blocks (buddy).
    pub slot_count: usize,
    /// Aligned capacity per slot in bytes (fixed) or min block size (buddy).
    pub slot_capacity: usize,
    /// Total backing memory size required in bytes (`slot_count * slot_capacity`).
    pub total_size: usize,
    /// Required base pointer alignment in bytes (power of two).
    pub alignment: usize,
}

/// Caller-provisioned backing region returned by a custom ring provider.
///
/// Covers NUMA-local allocation (`mbind`), ephemeral `mmap`, RDMA
/// `ibv_reg_mr`/`ibv_dereg_mr`, `io_uring` registered buffers, and
/// confidential-compute private/shared memory.
pub struct RingRegion<D: Dealloc, M: Send + Sync + 'static = ()> {
    /// Non-null, properly aligned pointer to at least `len` bytes of
    /// exclusively owned backing memory.
    pub ptr: NonNull<u8>,
    /// Length of the backing region in bytes (must be `>= spec.total_size`).
    pub len: usize,
    /// Deallocator called once when the ring drops (after all allocations are
    /// released, scrubbed under `InitPolicy::Zero`, and `meta` has been
    /// dropped), or immediately if the returned region fails alignment/length
    /// validation. Runs on whichever thread drops the final reference keeping
    /// the ring alive (`Buffer`, `Bytes`, `RawRegion`, or the arena).
    pub dealloc: D,
    /// Per-ring metadata (default `()`), stored once on the ring inner and
    /// readable in O(1) from [`Buffer::ring_meta`](crate::Buffer::ring_meta)
    /// (and `RawRegion::ring_meta` with `hazmat-raw-access`).
    ///
    /// The default unit type `()` is treated as "no metadata" (zero heap
    /// allocation, so `ring_meta::<()>()` returns `None`).
    pub meta: M,
}

/// Internal type-erased form of [`RingRegion`].
pub(crate) struct ErasedRingRegion {
    pub(crate) ptr: NonNull<u8>,
    pub(crate) len: usize,
    pub(crate) dealloc: ErasedDealloc,
    pub(crate) meta: Option<Box<dyn Any + Send + Sync>>,
}

impl ErasedRingRegion {
    pub(crate) fn try_from_typed<D: Dealloc, M: Send + Sync + 'static>(
        region: RingRegion<D, M>,
    ) -> Result<Self, BuildError> {
        let ptr = region.ptr;
        let len = region.len;
        let meta = if TypeId::of::<M>() == TypeId::of::<()>() {
            None
        } else {
            match try_box(region.meta) {
                Ok(boxed) => Some(boxed as Box<dyn Any + Send + Sync>),
                Err(meta) => {
                    // Drop caller metadata (e.g. RDMA `ibv_mr`) strictly BEFORE
                    // releasing backing memory via `Dealloc::dealloc`.
                    drop(meta);
                    // SAFETY: provider transferred ownership of `ptr..ptr+len`
                    // and `dealloc`; release it instead of leaking on metadata OOM.
                    unsafe { region.dealloc.dealloc(ptr.as_ptr(), len) };
                    return Err(BuildError::OutOfMemory);
                }
            }
        };
        let dealloc = match ErasedDealloc::try_new(region.dealloc) {
            Ok(erased) => erased,
            Err(dealloc) => {
                drop(meta);
                // SAFETY: same ownership release when erasing `dealloc` OOMs.
                unsafe { dealloc.dealloc(ptr.as_ptr(), len) };
                return Err(BuildError::OutOfMemory);
            }
        };
        Ok(Self {
            ptr,
            len,
            dealloc,
            meta,
        })
    }

    /// Drop metadata before releasing the backing region on validation or
    /// construction errors, preserving the documented teardown order.
    pub(crate) unsafe fn release(self) {
        drop(self.meta);
        // SAFETY: caller upholds `Dealloc::dealloc` contract for `ptr..ptr+len`.
        unsafe { self.dealloc.dealloc(self.ptr.as_ptr(), self.len) };
    }
}

pub(crate) type ErasedProvider =
    Arc<dyn Fn(RingSpec) -> Result<ErasedRingRegion, BuildError> + Send + Sync>;
