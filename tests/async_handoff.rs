//! Handoff between one async waiter and one free that occur at the same time.
//!
//! In each round, buffers hold all the memory of the arena. The main thread
//! polls `allocate_async()` one time while a second thread drops one
//! buffer. After the join, the poll returned the buffer, or the poll returned
//! `Pending` and the free woke the waiter. A second poll then returns the
//! buffer. A poll that returned `Pending` with no wake is a lost wake if a sync
//! allocation then succeeds: the waiter stays parked while its memory is free.
//!
//! The waiter writes its registration and then reads the free bitmap. The free
//! writes the free bit and then reads the registration. A lost wake needs weak
//! memory, where each read can miss the write of the other side. x86-64
//! hardware does not show this result. Miri emulates weak memory and shows it.
//! Run the file under Miri with more than one seed, for example:
//!
//! ```text
//! MIRIFLAGS="-Zmiri-seed=3" cargo +nightly miri test --all-features --test async_handoff
//! ```
#![cfg(feature = "async-alloc")]

use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Wake, Waker};
use std::thread;

use arena_alligator::{
    BuddyArena, BuddyGeometry, Buffer, ElasticBuddyArena, ElasticFixedArena, ElasticPolicy,
    FixedArena, PageSize, PlacementPolicy,
};

const UNIT: usize = 4096;

/// Rounds per test. Each round can take a different interleaving. Miri runs
/// each round slowly, so it gets fewer rounds.
const ROUNDS: usize = if cfg!(miri) { 64 } else { 10_000 };

#[derive(Default)]
struct Flag(AtomicBool);

impl Wake for Flag {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

/// Polls `waiter` one time while another thread drops `held`, then asserts
/// that the outcome is not a lost wake.
fn handoff(
    round: usize,
    held: Buffer,
    waiter: impl Future<Output = Buffer>,
    try_allocate: impl Fn() -> Option<Buffer>,
) {
    let flag = Arc::new(Flag::default());
    let waker = Waker::from(Arc::clone(&flag));
    let mut cx = Context::from_waker(&waker);
    let mut waiter = pin!(waiter);

    let freer = thread::spawn(move || drop(held));
    let first = waiter.as_mut().poll(&mut cx);
    freer.join().unwrap();

    if first.is_ready() {
        return;
    }
    if flag.0.load(Ordering::SeqCst) {
        assert!(
            waiter.as_mut().poll(&mut cx).is_ready(),
            "round {round}: the free woke the waiter, but the second poll returned Pending"
        );
    } else {
        assert!(
            try_allocate().is_none(),
            "round {round}: lost wake: the poll returned Pending, the free did not wake the waiter, and the memory is free"
        );
    }
}

/// A free of the only slot wakes a waiter that registers at the same time.
#[test]
fn fixed_free_wakes_concurrent_waiter() {
    for round in 0..ROUNDS {
        let arena = FixedArena::with_slot_capacity(nz(1), nz(UNIT))
            .build_async()
            .unwrap();
        let held = arena.allocate().unwrap();
        handoff(round, held, arena.allocate_async(), || {
            arena.allocate().ok()
        });
    }
}

/// A free of the only block wakes a waiter that registers at the same time.
#[test]
fn buddy_free_wakes_concurrent_waiter() {
    for round in 0..ROUNDS {
        let arena = BuddyArena::builder(BuddyGeometry::exact(nz(UNIT), nz(UNIT)).unwrap())
            .build_async()
            .unwrap();
        let held = arena.allocate(nz(UNIT)).unwrap();
        handoff(
            round,
            held,
            async { arena.allocate_async(nz(UNIT)).await.unwrap() },
            || arena.allocate(nz(UNIT)).ok(),
        );
    }
}

/// A free of a block below the top order wakes a waiter that registers at
/// the same time. The buddy of the block stays allocated, so the free
/// publishes the block and does not merge it.
#[test]
fn buddy_free_below_top_order_wakes_concurrent_waiter() {
    for round in 0..ROUNDS {
        let arena = BuddyArena::builder(BuddyGeometry::exact(nz(2 * UNIT), nz(UNIT)).unwrap())
            .build_async()
            .unwrap();
        let held = arena.allocate(nz(UNIT)).unwrap();
        let _buddy = arena.allocate(nz(UNIT)).unwrap();
        handoff(
            round,
            held,
            async { arena.allocate_async(nz(UNIT)).await.unwrap() },
            || arena.allocate(nz(UNIT)).ok(),
        );
    }
}

fn elastic_handoff_policy() -> ElasticPolicy {
    ElasticPolicy::new()
        .expand_threshold_bps(8_000)
        .quiesce_threshold_bps(7_500)
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0)
        .placement(PlacementPolicy::FirstFit)
}

/// Elastic fixed: when all `max_rings` are full, freeing a slot on an
/// expansion ring wakes a concurrent waiter without lost wakes.
#[test]
fn elastic_fixed_free_wakes_concurrent_waiter() {
    let rounds = if cfg!(miri) { 16 } else { 2_000 };
    for round in 0..rounds {
        let arena = ElasticFixedArena::with_slot_capacity(nz(1), nz(UNIT), nz(2))
            .policy(elastic_handoff_policy())
            .page_size(PageSize::Unknown)
            .build_async()
            .unwrap();
        let _pin0 = arena.allocate().unwrap();
        let held1 = arena.allocate().unwrap();
        handoff(round, held1, arena.allocate_async(), || {
            arena.allocate().ok()
        });
    }
}

/// Elastic buddy: when all `max_rings` are full, freeing a block on an
/// expansion ring wakes a concurrent waiter without lost wakes.
#[test]
fn elastic_buddy_free_wakes_concurrent_waiter() {
    let rounds = if cfg!(miri) { 16 } else { 2_000 };
    for round in 0..rounds {
        let geo = BuddyGeometry::exact(nz(UNIT), nz(UNIT)).unwrap();
        let arena = ElasticBuddyArena::builder(geo, nz(2))
            .policy(elastic_handoff_policy())
            .page_size(PageSize::Unknown)
            .build_async()
            .unwrap();
        let _pin0 = arena.allocate(nz(UNIT)).unwrap();
        let held1 = arena.allocate(nz(UNIT)).unwrap();
        handoff(
            round,
            held1,
            async { arena.allocate_async(nz(UNIT)).await.unwrap() },
            || arena.allocate(nz(UNIT)).ok(),
        );
    }
}

/// Elastic buddy with `expansion_coefficient(2.0)`: freeing the only 2*UNIT
/// block on ring 1 wakes a concurrent 2*UNIT waiter even as ring 1 quiesces
/// and drops, letting the woken waiter re-expand ring 1.
#[test]
fn elastic_buddy_scaled_free_wakes_concurrent_waiter() {
    let rounds = if cfg!(miri) { 16 } else { 1_000 };
    for round in 0..rounds {
        let geo = BuddyGeometry::exact(nz(UNIT), nz(UNIT)).unwrap();
        let arena = ElasticBuddyArena::builder(geo, nz(2))
            .expansion_coefficient(2.0)
            .policy(elastic_handoff_policy())
            .page_size(PageSize::Unknown)
            .build_async()
            .unwrap();
        let held1 = arena.allocate(nz(2 * UNIT)).unwrap();
        handoff(
            round,
            held1,
            async { arena.allocate_async(nz(2 * UNIT)).await.unwrap() },
            || arena.allocate(nz(2 * UNIT)).ok(),
        );
    }
}
