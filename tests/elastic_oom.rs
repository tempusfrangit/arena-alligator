//! Integration tests injecting OOM failures at every single global-allocator
//! call during runtime elastic ring expansion.
//!
//! Verifies that fixed and buddy elastic arenas (both default heap-backed and
//! custom-provider-backed with metadata) never abort on metadata OOM, never
//! leak any already-acquired backing region, and recover cleanly once memory
//! is available again.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::num::NonZeroUsize;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arena_alligator::{
    AllocError, BuddyArena, BuddyGeometry, BuildError, Dealloc, ElasticBuddyArena,
    ElasticFixedArena, ElasticPolicy, FixedArena, InitPolicy, PageSize, PlacementPolicy,
    RingRegion, RingSpec,
};

struct CountdownAlloc;

/// 0 = disabled; `k >= 1` fails the `k`-th allocation call on an armed thread
/// with null and then disarms itself back to 0.
static FAIL_IN: AtomicUsize = AtomicUsize::new(0);
static TRIGGERED: AtomicUsize = AtomicUsize::new(0);
static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

thread_local! {
    /// Only intercept allocations on threads that explicitly armed OOM so
    /// `cargo test` harness threads running in parallel are never failed.
    static ARMED_THREAD: Cell<bool> = const { Cell::new(false) };
}

fn should_fail_alloc() -> bool {
    if !ARMED_THREAD.with(Cell::get) {
        return false;
    }
    let mut cur = FAIL_IN.load(Ordering::Relaxed);
    while cur > 0 {
        match FAIL_IN.compare_exchange_weak(cur, cur - 1, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(1) => {
                TRIGGERED.fetch_add(1, Ordering::Relaxed);
                return true;
            }
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    false
}

unsafe impl GlobalAlloc for CountdownAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if should_fail_alloc() {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if should_fail_alloc() {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountdownAlloc = CountdownAlloc;

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn fast_policy() -> ElasticPolicy {
    ElasticPolicy::new()
        .expand_threshold_bps(9_000)
        .quiesce_threshold_bps(5_000)
        .burst_override_bps(10_000)
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0)
        .placement(PlacementPolicy::FirstFit)
}

/// Non-ZST custom deallocator tracking live backing regions without relying on
/// `HeapDealloc` so `ErasedDealloc::try_new` exercises a real heap allocation.
struct TrackedDealloc {
    layout: Layout,
    live: Arc<AtomicUsize>,
    _pad: [u64; 2],
}

// SAFETY: `ptr` was allocated directly via `System.alloc(self.layout)`.
unsafe impl Dealloc for TrackedDealloc {
    unsafe fn dealloc(self, ptr: *mut u8, _len: usize) {
        self.live.fetch_sub(1, Ordering::SeqCst);
        unsafe { System.dealloc(ptr, self.layout) };
    }
}

struct RingMeta {
    ring_index: usize,
    _tag: [u64; 2],
}

fn arm_oom(step: usize) {
    TRIGGERED.store(0, Ordering::SeqCst);
    FAIL_IN.store(step, Ordering::SeqCst);
    ARMED_THREAD.with(|a| a.set(true));
}

fn disarm_oom() -> bool {
    ARMED_THREAD.with(|a| a.set(false));
    FAIL_IN.store(0, Ordering::SeqCst);
    TRIGGERED.swap(0, Ordering::SeqCst) > 0
}

fn exercise_fixed_heap_oom() {
    for step in 1..=32 {
        let arena = ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
            .policy(fast_policy())
            .init_policy(InitPolicy::Zero)
            .page_size(PageSize::Unknown)
            .build()
            .unwrap();

        // Fill ring 0 while blocking its preemptive expansion at step 1 so
        // ring 0 is 100% full and `active_rings == 1` before probing `step`.
        arm_oom(1);
        let b0 = arena.allocate().unwrap();
        assert!(disarm_oom());
        assert_eq!(arena.metrics().active_rings, 1);

        arm_oom(step);
        let res = arena.allocate();
        let hit_oom = disarm_oom();

        if hit_oom {
            assert!(
                matches!(res, Err(AllocError::ArenaFull)),
                "fixed heap step {step} expected ArenaFull on OOM"
            );
            assert_eq!(arena.metrics().active_rings, 1);
            // Recovery after OOM clears must succeed cleanly.
            let b1 = arena.allocate().unwrap();
            assert_eq!(arena.metrics().active_rings, 2);
            drop((b0, b1));
        } else {
            // Exhausted every allocation performed during ring 1 expansion.
            let b1 = res.unwrap();
            assert_eq!(arena.metrics().active_rings, 2);
            drop((b0, b1));
            assert!(
                step >= 5,
                "expected at least 5 allocations (2 bitmaps, dealloc, backing, RingArc), got {step}"
            );
            return;
        }
    }
    panic!("fixed heap expansion performed unexpectedly many allocations");
}

fn exercise_fixed_provider_oom() {
    for step in 1..=32 {
        let live = Arc::new(AtomicUsize::new(0));
        let live_cb = Arc::clone(&live);
        let provider =
            move |spec: RingSpec| -> Result<RingRegion<TrackedDealloc, RingMeta>, BuildError> {
                // Allocate backing directly from `System` so the countdown OOM hits
                // strictly the library's metadata allocations (`RingMeta`,
                // `ErasedDealloc`, `AtomicBitmap`, `zeroed_bitmap`, `RingArc`).
                let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                let raw = unsafe { System.alloc(layout) };
                let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
                live_cb.fetch_add(1, Ordering::SeqCst);
                Ok(RingRegion {
                    ptr,
                    len: spec.total_size,
                    dealloc: TrackedDealloc {
                        layout,
                        live: Arc::clone(&live_cb),
                        _pad: [0; 2],
                    },
                    meta: RingMeta {
                        ring_index: spec.ring_index,
                        _tag: [1, 2],
                    },
                })
            };

        let arena = unsafe {
            ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
                .policy(fast_policy())
                .init_policy(InitPolicy::Zero)
                .page_size(PageSize::Unknown)
                .with_provider(provider)
        }
        .build()
        .unwrap();

        arm_oom(1);
        let b0 = arena.allocate().unwrap();
        assert!(disarm_oom());
        assert_eq!(arena.metrics().active_rings, 1);
        assert_eq!(live.load(Ordering::SeqCst), 1);

        arm_oom(step);
        let res = arena.allocate();
        let hit_oom = disarm_oom();

        if hit_oom {
            assert!(
                matches!(res, Err(AllocError::ArenaFull)),
                "fixed provider step {step} expected ArenaFull on metadata OOM"
            );
            // Backing acquired by the provider MUST have been released via `TrackedDealloc`.
            assert_eq!(
                live.load(Ordering::SeqCst),
                1,
                "fixed provider leaked backing region on metadata OOM at step {step}"
            );
            assert_eq!(arena.metrics().active_rings, 1);

            let b1 = arena.allocate().unwrap();
            assert_eq!(b1.ring_meta::<RingMeta>().unwrap().ring_index, 1);
            assert_eq!(live.load(Ordering::SeqCst), 2);
            drop((b0, b1));
            drop(arena);
            assert_eq!(live.load(Ordering::SeqCst), 0);
        } else {
            let b1 = res.unwrap();
            assert_eq!(b1.ring_meta::<RingMeta>().unwrap().ring_index, 1);
            drop((b0, b1));
            drop(arena);
            assert_eq!(live.load(Ordering::SeqCst), 0);
            assert!(
                step >= 5,
                "expected at least 5 metadata allocations (meta, dealloc, 2 bitmaps, RingArc), got {step}"
            );
            return;
        }
    }
    panic!("fixed provider expansion performed unexpectedly many allocations");
}

fn exercise_buddy_heap_oom() {
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    for step in 1..=32 {
        let arena = ElasticBuddyArena::builder(geo, nz(2))
            .policy(fast_policy())
            .init_policy(InitPolicy::Zero)
            .page_size(PageSize::Unknown)
            .build()
            .unwrap();

        arm_oom(1);
        let b0 = arena.allocate(nz(1024)).unwrap();
        assert!(disarm_oom());
        assert_eq!(arena.metrics().active_rings, 1);

        arm_oom(step);
        let res = arena.allocate(nz(1024));
        let hit_oom = disarm_oom();

        if hit_oom {
            assert!(
                matches!(res, Err(AllocError::ArenaFull)),
                "buddy heap step {step} expected ArenaFull on OOM"
            );
            assert_eq!(arena.metrics().active_rings, 1);
            let b1 = arena.allocate(nz(1024)).unwrap();
            assert_eq!(arena.metrics().active_rings, 2);
            drop((b0, b1));
        } else {
            let b1 = res.unwrap();
            assert_eq!(arena.metrics().active_rings, 2);
            drop((b0, b1));
            assert!(
                step >= 6,
                "expected at least 6 heap allocations for buddy ring, got {step}"
            );
            return;
        }
    }
    panic!("buddy heap expansion performed unexpectedly many allocations");
}

fn exercise_buddy_provider_oom() {
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    for step in 1..=32 {
        let live = Arc::new(AtomicUsize::new(0));
        let live_cb = Arc::clone(&live);
        let provider =
            move |spec: RingSpec| -> Result<RingRegion<TrackedDealloc, RingMeta>, BuildError> {
                let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                let raw = unsafe { System.alloc(layout) };
                let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
                live_cb.fetch_add(1, Ordering::SeqCst);
                Ok(RingRegion {
                    ptr,
                    len: spec.total_size,
                    dealloc: TrackedDealloc {
                        layout,
                        live: Arc::clone(&live_cb),
                        _pad: [0; 2],
                    },
                    meta: RingMeta {
                        ring_index: spec.ring_index,
                        _tag: [3, 4],
                    },
                })
            };

        let arena = unsafe {
            ElasticBuddyArena::builder(geo, nz(2))
                .policy(fast_policy())
                .init_policy(InitPolicy::Zero)
                .page_size(PageSize::Unknown)
                .with_provider(provider)
        }
        .build()
        .unwrap();

        arm_oom(1);
        let b0 = arena.allocate(nz(1024)).unwrap();
        assert!(disarm_oom());
        assert_eq!(arena.metrics().active_rings, 1);
        assert_eq!(live.load(Ordering::SeqCst), 1);

        arm_oom(step);
        let res = arena.allocate(nz(1024));
        let hit_oom = disarm_oom();

        if hit_oom {
            assert!(
                matches!(res, Err(AllocError::ArenaFull)),
                "buddy provider step {step} expected ArenaFull on metadata OOM"
            );
            assert_eq!(
                live.load(Ordering::SeqCst),
                1,
                "buddy provider leaked backing region on metadata OOM at step {step}"
            );
            assert_eq!(arena.metrics().active_rings, 1);

            let b1 = arena.allocate(nz(1024)).unwrap();
            assert_eq!(b1.ring_meta::<RingMeta>().unwrap().ring_index, 1);
            assert_eq!(live.load(Ordering::SeqCst), 2);
            drop((b0, b1));
            drop(arena);
            assert_eq!(live.load(Ordering::SeqCst), 0);
        } else {
            let b1 = res.unwrap();
            assert_eq!(b1.ring_meta::<RingMeta>().unwrap().ring_index, 1);
            drop((b0, b1));
            drop(arena);
            assert_eq!(live.load(Ordering::SeqCst), 0);
            assert!(
                step >= 7,
                "expected at least 7 metadata allocations for buddy provider ring, got {step}"
            );
            return;
        }
    }
    panic!("buddy provider expansion performed unexpectedly many allocations");
}

#[test]
fn runtime_expansion_handles_metadata_oom_without_abort_or_leak() {
    let _guard = TEST_LOCK.lock().unwrap();
    exercise_fixed_heap_oom();
    exercise_fixed_provider_oom();
    exercise_buddy_heap_oom();
    exercise_buddy_provider_oom();
}

#[cfg(feature = "async-alloc")]
#[test]
fn contended_async_buddy_oom_rollback_wake_is_allocation_free() {
    use std::future::Future;
    use std::sync::Barrier;

    let _guard = TEST_LOCK.lock().unwrap();

    // Sustained OOM mode: fails every global allocation while armed.
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);
    let ring1_attempts = Arc::new(AtomicUsize::new(0));
    let attempts_cb = Arc::clone(&ring1_attempts);

    let provider = move |spec: RingSpec| -> Result<RingRegion<TrackedDealloc, ()>, BuildError> {
        if spec.ring_index == 1 && attempts_cb.fetch_add(1, Ordering::SeqCst) == 0 {
            entered_cb.wait();
            release_cb.wait();
            // Arm OOM on this provisioning thread right before returning Err so
            // `ProvisionGuard::drop` -> `wake_on_provision_abort()` ->
            // `NotifyWaiters::buddy_wake` runs under active OOM without
            // interfering with any other test harness thread.
            arm_oom(1);
            return Err(BuildError::OutOfMemory);
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { System.alloc(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: TrackedDealloc {
                layout,
                live: Arc::new(AtomicUsize::new(1)),
                _pad: [0; 2],
            },
            meta: (),
        })
    };

    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(2))
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    // Fill ring 0 while blocking preemptive expansion (ring 1 attempt 0 is NOT
    // started yet because we use `expand_threshold_bps = 9000` -> actually
    // 512/1024 = 50% stays on ring 0; allocate 2nd 512B on a thread so it enters
    // ring 1 provisioning).
    let b0 = arena.allocate(nz(512)).unwrap();
    assert_eq!(arena.metrics().active_rings, 1);

    let prov_arena = arena.clone();
    let prov_thread = std::thread::spawn(move || {
        let res = prov_arena.allocate(nz(512));
        let wake_allocated = disarm_oom();
        (res, wake_allocated)
    });
    entered.wait();

    // Register a real parked waiter on `NotifyWaiters` and trigger
    // `provisioning_contention` while ring 1 is `Provisioning`.
    let rt = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap();
    let waiter_arena = arena.clone();
    let mut fut = Box::pin(async move { waiter_arena.allocate_async(nz(512)).await });
    // Poll once so the waiter observes `AlreadyProvisioning` (setting
    // `provisioning_contention = true`) and parks on `NotifyWaiters`.
    let waker = std::task::Waker::noop();
    let mut cx = std::task::Context::from_waker(waker);
    rt.block_on(async {
        let poll = fut.as_mut().poll(&mut cx);
        assert!(poll.is_pending());
    });

    // Unblock `prov_thread`, which arms OOM on itself right before returning Err.
    release.wait();
    let (res, wake_allocated) = prov_thread.join().unwrap();
    let b1 = res.unwrap();
    assert!(
        !wake_allocated,
        "NotifyWaiters::buddy_wake performed a heap allocation during OOM rollback"
    );

    drop(fut);
    drop((b0, b1));
    drop(arena);
}

#[test]
fn non_elastic_builders_do_not_leak_slab_on_metadata_oom() {
    let _guard = TEST_LOCK.lock().unwrap();

    // FixedArena: fail each metadata/backing allocation step before `Arc::new`.
    for step in 1..=4 {
        arm_oom(step);
        let res = FixedArena::with_slot_capacity(nz(4), nz(64))
            .init_policy(InitPolicy::Zero)
            .page_size(PageSize::Unknown)
            .build();
        let hit_oom = disarm_oom();
        assert!(hit_oom, "expected fixed builder OOM at step {step}");
        assert!(matches!(res, Err(BuildError::OutOfMemory)));
    }

    // BuddyArena: fail each metadata/backing allocation step before `Arc::new`.
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    for step in 1..=6 {
        arm_oom(step);
        let res = BuddyArena::builder(geo)
            .init_policy(InitPolicy::Zero)
            .page_size(PageSize::Unknown)
            .build();
        let hit_oom = disarm_oom();
        assert!(hit_oom, "expected buddy builder OOM at step {step}");
        assert!(matches!(res, Err(BuildError::OutOfMemory)));
    }
}
