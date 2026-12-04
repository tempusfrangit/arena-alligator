//! Per-slot lifecycle state machine and lock-free entrant guard.
//!
//! Each ring slot packs a 2-bit lifecycle tag (`Empty`, `Provisioning`,
//! `Allocating`, `Quiescing`) together with an active entrant count inside a
//! single cache-line-aligned `AtomicUsize` guarding an `UnsafeCell<SlotStorage>`.
//!
//! Fast-path allocators increment the entrant count while the state is
//! `Allocating`, read `&RingArc<R>` with zero locks and zero `Arc` refcount
//! traffic on a miss, and decrement the entrant count on exit. Mutating
//! transitions are serialized by the owning controller's transition lock and
//! wait for `entrants == 0` after switching out of `Allocating` before touching
//! `SlotStorage`, preserving Rust aliasing rules under both Miri and Loom.

use crate::bitmap::CacheAligned;
use crate::sync::atomic::{AtomicUsize, Ordering};
use crate::sync::cell::UnsafeCell;
use crate::sync::hint;
use crate::sync::ring_ref::{self, RingArc, RingWeak};

const STATE_EMPTY: usize = 0;
const STATE_PROVISIONING: usize = 1;
const STATE_ALLOCATING: usize = 2;
const STATE_QUIESCING: usize = 3;

const STATE_MASK: usize = 0b11;
const ENTRANT_UNIT: usize = 1 << 2;

/// Lifecycle state of one elastic ring slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RingState {
    /// No backing ring is installed in this slot.
    Empty,
    /// Single-flight provisioning is in progress for this slot.
    Provisioning,
    /// Slot holds a strong reference to a live ring open for allocations.
    Allocating,
    /// Slot holds a weak reference to a draining ring closed to new
    /// allocations.
    Quiescing,
}

impl RingState {
    #[inline]
    fn from_bits(bits: usize) -> Self {
        match bits & STATE_MASK {
            STATE_EMPTY => Self::Empty,
            STATE_PROVISIONING => Self::Provisioning,
            STATE_ALLOCATING => Self::Allocating,
            STATE_QUIESCING => Self::Quiescing,
            _ => unreachable!(),
        }
    }
}

enum SlotStorage<R> {
    Empty,
    Allocating(RingArc<R>),
    Quiescing(RingWeak<R>),
}

/// One slot in the fixed-size ring table (`0..max_rings`).
pub(crate) struct RingSlot<R> {
    state: CacheAligned<AtomicUsize>,
    storage: UnsafeCell<SlotStorage<R>>,
}

// SAFETY: `SlotStorage<R>` is only accessed concurrently as shared `&RingArc<R>`
// by `SlotEntrant` holders while `state & STATE_MASK == STATE_ALLOCATING` and
// `entrants > 0`, and mutably only when no entrant exists and the controller's
// transition lock is held.
unsafe impl<R: Send + Sync> Send for RingSlot<R> {}
unsafe impl<R: Send + Sync> Sync for RingSlot<R> {}

impl<R> RingSlot<R> {
    /// Create an empty slot.
    pub(crate) fn new_empty() -> Self {
        Self {
            state: CacheAligned(AtomicUsize::new(STATE_EMPTY)),
            storage: UnsafeCell::new(SlotStorage::Empty),
        }
    }

    /// Create a slot pre-populated in `Allocating` state (used for permanent
    /// base ring `0`).
    pub(crate) fn new_allocating(ring: RingArc<R>) -> Self {
        Self {
            state: CacheAligned(AtomicUsize::new(STATE_ALLOCATING)),
            storage: UnsafeCell::new(SlotStorage::Allocating(ring)),
        }
    }

    /// Observe the current lifecycle state.
    #[inline]
    pub(crate) fn state(&self) -> RingState {
        RingState::from_bits(self.state.0.load(Ordering::Acquire))
    }

    /// Fast-path lock-free entry into an `Allocating` slot.
    ///
    /// Returns `None` if the slot is not currently `Allocating`. While the
    /// returned [`SlotEntrant`] is alive, the controller cannot downgrade or
    /// replace this slot's backing `RingArc<R>`.
    #[inline]
    pub(crate) fn enter(&self) -> Option<SlotEntrant<'_, R>> {
        let mut cur = self.state.0.load(Ordering::Relaxed);
        loop {
            if (cur & STATE_MASK) != STATE_ALLOCATING {
                return None;
            }
            let next = cur.checked_add(ENTRANT_UNIT)?;
            match self.state.0.compare_exchange_weak(
                cur,
                next,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(SlotEntrant { slot: self }),
                Err(actual) => cur = actual,
            }
        }
    }

    /// Claim this slot for single-flight provisioning from `Empty`.
    ///
    /// Caller must hold the controller transition lock.
    pub(crate) fn begin_provisioning_from_empty(&self) {
        let prev = self.state.0.load(Ordering::Acquire);
        debug_assert_eq!(prev, STATE_EMPTY);
        self.state.0.store(STATE_PROVISIONING, Ordering::Release);
    }

    /// Attempt to re-open a `Quiescing` slot via `Weak::upgrade()`.
    ///
    /// - If the draining ring is still alive, transitions `Quiescing ->
    ///   Allocating`, returns `Ok(arc)` (a clone of the re-opened ring so the
    ///   caller can update its flags/metrics).
    /// - If the draining ring already dropped, clears the dead `Weak`,
    ///   transitions `Quiescing -> Provisioning`, and returns `Err(())`.
    ///
    /// Caller must hold the controller transition lock.
    pub(crate) fn reopen_or_begin_provisioning(&self) -> Result<RingArc<R>, ()> {
        let prev = self.state.0.load(Ordering::Acquire);
        debug_assert_eq!(prev, STATE_QUIESCING);

        // SAFETY: Transition lock is held and state is QUIESCING with 0
        // entrants (guaranteed by `quiesce()` waiting for entrants == 0).
        let upgraded = self.storage.with_mut(|ptr| unsafe {
            let storage = &mut *ptr;
            let upgraded = match storage {
                SlotStorage::Quiescing(weak) => weak.upgrade(),
                _ => unreachable!("slot in QUIESCING must hold SlotStorage::Quiescing"),
            };
            match upgraded {
                Some(arc) => {
                    let cloned = arc.clone();
                    *storage = SlotStorage::Allocating(arc);
                    Ok(cloned)
                }
                None => {
                    *storage = SlotStorage::Empty;
                    Err(())
                }
            }
        });

        match upgraded {
            Ok(arc) => {
                // Release publishes `SlotStorage::Allocating` to future
                // `enter()` Acquire CASes.
                self.state.0.store(STATE_ALLOCATING, Ordering::Release);
                Ok(arc)
            }
            Err(()) => {
                self.state.0.store(STATE_PROVISIONING, Ordering::Release);
                Err(())
            }
        }
    }

    /// Install a freshly provisioned ring into a `Provisioning` slot and open
    /// it for allocations.
    ///
    /// Caller must hold the controller transition lock.
    pub(crate) fn finish_provisioning(&self, ring: RingArc<R>) {
        let prev = self.state.0.load(Ordering::Acquire);
        debug_assert_eq!(prev, STATE_PROVISIONING);

        // SAFETY: Transition lock is held and state is PROVISIONING with 0
        // entrants; no reader can observe `storage`.
        self.storage.with_mut(|ptr| unsafe {
            *ptr = SlotStorage::Allocating(ring);
        });
        // Release publishes `SlotStorage::Allocating` to future `enter()`.
        self.state.0.store(STATE_ALLOCATING, Ordering::Release);
    }

    /// Revert a failed or aborted `Provisioning` slot back to `Empty`.
    ///
    /// Caller must hold the controller transition lock.
    pub(crate) fn abort_provisioning(&self) {
        let prev = self.state.0.load(Ordering::Acquire);
        debug_assert_eq!(prev, STATE_PROVISIONING);

        // SAFETY: Transition lock is held and state is PROVISIONING with 0
        // entrants.
        self.storage.with_mut(|ptr| unsafe {
            *ptr = SlotStorage::Empty;
        });
        self.state.0.store(STATE_EMPTY, Ordering::Release);
    }

    /// Transition an `Allocating` slot to `Quiescing`, waiting for all active
    /// entrants to exit before downgrading its strong `RingArc<R>` to
    /// `RingWeak<R>`.
    ///
    /// Returns the controller's strong `RingArc<R>` so the caller can drop it
    /// **outside** the controller transition lock (avoiding holding the lock
    /// across `Dealloc` or drop callbacks).
    ///
    /// Caller must hold the controller transition lock and must NOT hold a
    /// [`SlotEntrant`] on this slot.
    pub(crate) fn quiesce(&self) -> RingArc<R> {
        let mut cur = self.state.0.load(Ordering::Relaxed);
        loop {
            debug_assert_eq!(cur & STATE_MASK, STATE_ALLOCATING);
            let next = (cur & !STATE_MASK) | STATE_QUIESCING;
            match self
                .state
                .0
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }

        // Wait for every active fast-path entrant to exit. Acquire pairs with
        // `SlotEntrant::drop`'s Release `fetch_sub`.
        while (self.state.0.load(Ordering::Acquire) & !STATE_MASK) != 0 {
            hint::spin_loop();
        }

        // SAFETY: State is QUIESCING (blocking new entrants), all prior
        // entrants have exited with Release-Acquire synchronization, and the
        // controller transition lock serializes all mutators.
        self.storage.with_mut(|ptr| unsafe {
            let storage = &mut *ptr;
            let old = core::mem::replace(storage, SlotStorage::Empty);
            let SlotStorage::Allocating(arc) = old else {
                unreachable!("slot in ALLOCATING must hold SlotStorage::Allocating");
            };
            let weak = ring_ref::downgrade(&arc);
            *storage = SlotStorage::Quiescing(weak);
            arc
        })
    }
}

/// Active fast-path guard pinning a `RingSlot` in `Allocating` while an
/// allocation probes its backing ring.
pub(crate) struct SlotEntrant<'a, R> {
    slot: &'a RingSlot<R>,
}

impl<R> SlotEntrant<'_, R> {
    /// Access the slot's backing `RingArc<R>` without bumping its strong count.
    #[inline]
    pub(crate) fn with_ring<T>(&self, f: impl FnOnce(&RingArc<R>) -> T) -> T {
        // SAFETY: While `SlotEntrant` is alive, `entrants >= 1` prevents
        // `quiesce()` from mutating `storage`, and `enter()`'s Acquire CAS
        // synchronized with the Release store that published `Allocating`.
        self.slot.storage.with(|ptr| unsafe {
            match &*ptr {
                SlotStorage::Allocating(arc) => f(arc),
                _ => unreachable!("SlotEntrant guarantees SlotStorage::Allocating"),
            }
        })
    }
}

impl<R> Drop for SlotEntrant<'_, R> {
    #[inline]
    fn drop(&mut self) {
        // Release synchronizes with `quiesce()`'s Acquire spin on `entrants == 0`.
        self.slot.state.0.fetch_sub(ENTRANT_UNIT, Ordering::Release);
    }
}
