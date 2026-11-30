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

use arena_alligator::{BuddyArena, BuddyGeometry, Buffer, FixedArena};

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
