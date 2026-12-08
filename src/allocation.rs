use crate::arena::ArenaInner;
use crate::buddy::BuddyArenaInner;
use crate::elastic::ManagedRing;
use crate::elastic::buddy::BuddyRing;
use crate::elastic::fixed::FixedRing;
use crate::sync::Arc;
use crate::sync::ring_ref::RingArc;

pub(crate) enum Allocation {
    Fixed {
        inner: Arc<ArenaInner>,
        slot_idx: usize,
    },
    ElasticFixed {
        ring: RingArc<ManagedRing<FixedRing>>,
        slot_idx: usize,
    },
    Buddy {
        inner: Arc<BuddyArenaInner>,
        order: usize,
        block_idx: usize,
    },
    ElasticBuddy {
        ring: RingArc<ManagedRing<BuddyRing>>,
        order: usize,
        block_idx: usize,
    },
}

struct Defer<F: FnOnce()>(Option<F>);

impl<F: FnOnce()> Drop for Defer<F> {
    #[inline]
    fn drop(&mut self) {
        if let Some(f) = self.0.take() {
            f();
        }
    }
}

impl Allocation {
    pub(crate) fn release(&self) {
        match *self {
            Self::Fixed {
                ref inner,
                slot_idx,
            } => {
                if inner.init_policy == crate::arena::InitPolicy::Zero {
                    let offset = slot_idx * inner.slot_capacity;
                    // SAFETY: slot is exclusively owned (not yet freed). ptr+offset is valid.
                    unsafe {
                        crate::arena::zeroize_region(inner.ptr.add(offset), inner.slot_capacity);
                    }
                    if let Some(ref zeroed_bm) = inner.zeroed_bitmap {
                        zeroed_bm.set_range(slot_idx, slot_idx + 1);
                    }
                }
                // Record the free before the slot becomes claimable. In the
                // other order, the metrics can count a concurrent allocation
                // first, and a snapshot then shows more live bytes than the
                // arena reserves.
                inner.metrics.record_free(inner.slot_capacity);
                inner.bitmap.free(slot_idx);
                #[cfg(feature = "async-alloc")]
                if let Some(wake_handle) = &inner.wake_handle {
                    crate::async_alloc::wake_containing_secondary_panic(|| wake_handle.wake());
                }
            }
            Self::ElasticFixed { ref ring, slot_idx } => {
                let r = ring.ring();
                if r.inner.init_policy == crate::arena::InitPolicy::Zero {
                    let offset = slot_idx * r.inner.slot_capacity;
                    // SAFETY: slot is exclusively owned (not yet freed). ptr+offset is valid.
                    unsafe {
                        crate::arena::zeroize_region(
                            r.inner.ptr.add(offset),
                            r.inner.slot_capacity,
                        );
                    }
                    if let Some(ref zeroed_bm) = r.inner.zeroed_bitmap {
                        zeroed_bm.set_range(slot_idx, slot_idx + 1);
                    }
                }
                r.record_slot_freed();
                r.inner.bitmap.free(slot_idx);
                // Run `maybe_quiesce` after waking waiters so ring teardown
                // never delays wake delivery, while still executing if a
                // custom waiter panics.
                let _quiesce = Defer(Some(|| {
                    if ring.has_quiesce_candidate() {
                        r.maybe_quiesce();
                    }
                }));
                #[cfg(feature = "async-alloc")]
                if let Some(wake_handle) = &r.inner.wake_handle {
                    crate::async_alloc::wake_containing_secondary_panic(|| wake_handle.wake());
                }
            }
            Self::Buddy {
                ref inner,
                order,
                block_idx,
            } => {
                inner.metrics.record_free(inner.block_size(order));
                inner.release_block(order, block_idx);
            }
            Self::ElasticBuddy {
                ref ring,
                order,
                block_idx,
            } => {
                let r = ring.ring();
                let block_size = r.inner.block_size(order);
                // SAFETY: caller exclusively owns `(order, block_idx)`.
                unsafe { r.inner.scrub_on_release(order, block_idx) };
                r.record_block_freed(block_size);
                let (final_order, coalesces) = r.inner.free_and_coalesce(order, block_idx);
                if coalesces > 0 {
                    r.record_coalesces(coalesces);
                }
                let _quiesce = Defer(Some(|| {
                    if ring.has_quiesce_candidate() {
                        r.maybe_quiesce();
                    }
                }));
                #[cfg(feature = "async-alloc")]
                if let Some(wake_handle) = &r.inner.wake_handle {
                    // When `expansion_coefficient > 1.0`, higher-order waiters
                    // parked after a transient expansion failure cannot be
                    // woken by lower-order ring frees alone. While more rings
                    // can still be opened, widen the wake to `global_max_order`
                    // so a recovered provider can satisfy those waiters.
                    let wake_order = if r.global_max_order > r.inner.max_order && ring.can_expand()
                    {
                        r.global_max_order
                    } else {
                        final_order
                    };
                    crate::async_alloc::wake_containing_secondary_panic(|| {
                        wake_handle.wake(wake_order);
                    });
                }
                #[cfg(not(feature = "async-alloc"))]
                let _ = final_order;
            }
        }
    }

    pub(crate) fn record_frozen(&self) {
        match self {
            Self::Fixed { inner, .. } => inner.metrics.record_frozen(),
            Self::ElasticFixed { ring, .. } => ring.ring().record_frozen(),
            Self::Buddy { inner, .. } => inner.metrics.record_frozen(),
            Self::ElasticBuddy { ring, .. } => ring.ring().record_frozen(),
        }
    }

    pub(crate) fn record_spill(&self) {
        match self {
            Self::Fixed { inner, .. } => inner.metrics.record_spill(),
            Self::ElasticFixed { ring, .. } => ring.ring().record_spill(),
            Self::Buddy { inner, .. } => inner.metrics.record_spill(),
            Self::ElasticBuddy { ring, .. } => ring.ring().record_spill(),
        }
    }

    #[inline]
    pub(crate) fn ring_meta<M: 'static>(&self) -> Option<&M> {
        match self {
            Self::Fixed { inner, .. } => inner.ring_meta(),
            Self::ElasticFixed { ring, .. } => ring.ring().inner.ring_meta(),
            Self::Buddy { inner, .. } => inner.ring_meta(),
            Self::ElasticBuddy { ring, .. } => ring.ring().inner.ring_meta(),
        }
    }
}

impl core::fmt::Debug for Allocation {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Fixed { slot_idx, .. } => {
                f.debug_struct("Fixed").field("slot_idx", slot_idx).finish()
            }
            Self::ElasticFixed { slot_idx, .. } => f
                .debug_struct("ElasticFixed")
                .field("slot_idx", slot_idx)
                .finish(),
            Self::Buddy {
                order, block_idx, ..
            } => f
                .debug_struct("Buddy")
                .field("order", order)
                .field("block_idx", block_idx)
                .finish(),
            Self::ElasticBuddy {
                order, block_idx, ..
            } => f
                .debug_struct("ElasticBuddy")
                .field("order", order)
                .field("block_idx", block_idx)
                .finish(),
        }
    }
}
