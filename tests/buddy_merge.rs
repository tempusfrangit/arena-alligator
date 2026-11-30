//! Concurrent frees of two buddy blocks.
//!
//! The arena has two minimum blocks. In each round the main thread allocates
//! the two blocks and gives one buffer to each of two worker threads. The
//! workers meet at a barrier and drop their buffers at the same time. After
//! the two drops, the two blocks must be one free block again, so an
//! allocation of the whole arena must succeed.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

use arena_alligator::{BuddyArena, BuddyGeometry, Buffer};

const MIN_BLOCK: usize = 64;

/// Two buddy blocks that two threads free at the same time merge into one
/// free block. No round may leave the two blocks free and not merged.
#[test]
fn buddies_freed_together_merge_into_one_block() {
    let rounds = if cfg!(miri) { 8 } else { 20_000 };
    let min = NonZeroUsize::new(MIN_BLOCK).unwrap();
    let whole = NonZeroUsize::new(2 * MIN_BLOCK).unwrap();
    let arena = BuddyArena::builder(BuddyGeometry::exact(whole, min).unwrap())
        .build()
        .unwrap();
    let arrived = AtomicUsize::new(0);
    let (done_tx, done_rx) = mpsc::channel::<()>();

    thread::scope(|s| {
        let workers: Vec<mpsc::Sender<Buffer>> = (0..2)
            .map(|_| {
                let (tx, rx) = mpsc::channel::<Buffer>();
                let done_tx = done_tx.clone();
                let arrived = &arrived;
                s.spawn(move || {
                    for (round, buf) in rx.into_iter().enumerate() {
                        // A blocking barrier wakes its waiters some
                        // microseconds apart, and a free takes much less time.
                        // A spin barrier makes the two frees overlap.
                        arrived.fetch_add(1, Ordering::AcqRel);
                        let mut spins = 0u32;
                        while arrived.load(Ordering::Acquire) < 2 * (round + 1) {
                            // With fewer idle cores than threads, the other
                            // worker cannot arrive while this thread spins.
                            if spins < 1000 {
                                spins += 1;
                                std::hint::spin_loop();
                            } else {
                                thread::yield_now();
                            }
                        }
                        drop(buf);
                        done_tx.send(()).unwrap();
                    }
                });
                tx
            })
            .collect();

        for round in 0..rounds {
            // Both allocations come before the first send. A failed
            // allocation then cannot leave one worker in the barrier.
            let bufs: Vec<Buffer> = workers
                .iter()
                .map(|_| {
                    arena
                        .allocate(min)
                        .unwrap_or_else(|e| panic!("round {round}: minimum block: {e:?}"))
                })
                .collect();
            for (worker, buf) in workers.iter().zip(bufs) {
                worker.send(buf).unwrap();
            }
            for _ in 0..workers.len() {
                done_rx.recv().unwrap();
            }
            let merged = arena.allocate(whole).unwrap_or_else(|e| {
                panic!(
                    "round {round}: no block is in use, but an allocation of the whole arena fails: {e:?}"
                )
            });
            drop(merged);
        }
    });
}
