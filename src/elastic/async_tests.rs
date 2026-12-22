use core::alloc::Layout;
use core::future::Future;
use core::num::NonZeroUsize;
use core::pin::Pin;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicUsize, Ordering};
use core::task::{Context, Poll};

use alloc::sync::Arc;
use alloc::vec::Vec;
use bytes::BufMut;
use tokio::time::{Duration, timeout};

#[cfg(feature = "hazmat-raw-access")]
use crate::InitPolicy;
use crate::async_alloc::{BuddyWaiter, NotifyWaiters, WaitRegistration, Waiter};
use crate::{
    AllocError, BuddyGeometry, BuildError, ElasticBuddyArena, ElasticFixedArena, ElasticPolicy,
    HeapDealloc, PageSize, PlacementPolicy, RingRegion, RingSpec,
};

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn fast_policy() -> ElasticPolicy {
    ElasticPolicy::new()
        .expand_threshold_bps(8_000)
        .quiesce_threshold_bps(7_500)
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0)
        .placement(PlacementPolicy::FirstFit)
}

/// Non-`Clone` waiter wrapper to verify manual `Clone` on async elastic arenas
/// does not fall back through `Deref` to the sync arena.
struct NonCloneWaiter {
    inner: NotifyWaiters,
    wakes: Arc<AtomicUsize>,
}

struct ForwardingReg<R>(R);

impl<R: Future<Output = ()>> Future for ForwardingReg<R> {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        // SAFETY: structural projection to pinned inner registration.
        unsafe { self.map_unchecked_mut(|s| &mut s.0) }.poll(cx)
    }
}

impl<R: WaitRegistration> WaitRegistration for ForwardingReg<R> {
    fn prepare(self: Pin<&mut Self>) {
        // SAFETY: structural projection.
        unsafe { self.map_unchecked_mut(|s| &mut s.0) }.prepare();
    }

    fn revoke(self: Pin<&mut Self>) {
        // SAFETY: structural projection.
        unsafe { self.map_unchecked_mut(|s| &mut s.0) }.revoke();
    }

    fn consume(self: Pin<&mut Self>) {
        // SAFETY: structural projection.
        unsafe { self.map_unchecked_mut(|s| &mut s.0) }.consume();
    }
}

impl Waiter for NonCloneWaiter {
    type Registration = ForwardingReg<<NotifyWaiters as Waiter>::Registration>;

    fn register(&self) -> Self::Registration {
        ForwardingReg(Waiter::register(&self.inner))
    }

    fn wake(&self) {
        self.wakes.fetch_add(1, Ordering::SeqCst);
        Waiter::wake(&self.inner);
    }
}

impl BuddyWaiter for NonCloneWaiter {
    type Registration = ForwardingReg<<NotifyWaiters as BuddyWaiter>::Registration>;

    fn register(&self, order: usize) -> Self::Registration {
        ForwardingReg(BuddyWaiter::register(&self.inner, order))
    }

    fn wake(&self, freed_order: usize) {
        self.wakes.fetch_add(1, Ordering::SeqCst);
        BuddyWaiter::wake(&self.inner, freed_order);
    }
}

#[tokio::test]
async fn elastic_fixed_async_expands_before_parking_and_wakes_on_release() {
    let arena = ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build_async()
        .unwrap();

    // Fill all 4 slots across 2 rings without parking.
    let mut held = Vec::new();
    for _ in 0..4 {
        let buf = timeout(Duration::from_secs(1), arena.allocate_async())
            .await
            .expect("should expand without parking");
        held.push(buf);
    }
    assert_eq!(arena.metrics().active_rings, 2);
    assert_eq!(arena.metrics().expansions, 1);

    // 5th allocation parks until a slot releases.
    let arena_wait = arena.clone();
    let waiter = tokio::spawn(async move { arena_wait.allocate_async().await });
    tokio::task::yield_now().await;
    assert!(!waiter.is_finished());

    // Release one slot from ring 1 -> waiter wakes and acquires it.
    held.pop();
    let buf = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("waiter should wake after release")
        .unwrap();
    drop((held, buf));

    let m = arena.metrics();
    assert_eq!(m.bytes_live, 0);
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.drops, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn elastic_fixed_async_wakes_waiters_parked_during_concurrent_provisioning() {
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 {
            entered_cb.wait();
            release_cb.wait();
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    // Ring 0 has 2 slots (1/2 = 50% stays on 1 ring; 2/2 = 100% triggers
    // preemptive expansion of 4-slot ring 1).
    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
            .expansion_coefficient(2.0) // ring 0: 2 slots, ring 1: 4 slots
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    let b0 = arena.allocate().unwrap(); // 1/2 = 50% < 80% -> stays at 1 ring

    // Spawn T_prov on an OS thread: allocates slot 2/2 on ring 0 (100% >= 80%),
    // entering `provider(ring 1)` and blocking on `release` barrier.
    // Crucially, T_prov HOLDS its buffer until after the parked async waiters
    // complete, proving `wake_for_expand` (not a free) woke them!
    let prov_arena = arena.clone();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let prov_thread = std::thread::spawn(move || {
        let b1 = prov_arena.allocate().unwrap();
        done_rx.recv().unwrap();
        drop(b1);
    });

    // Wait until T_prov is definitely inside `provider(ring 1)` (`Provisioning`).
    entered.wait();

    // Now ring 0 is 100% full and ring 1 is `Provisioning`. Spawn 2 async
    // waiters; both observe `AlreadyProvisioning` and park.
    let w1 = {
        let a = arena.clone();
        tokio::spawn(async move { a.allocate_async().await })
    };
    let w2 = {
        let a = arena.clone();
        tokio::spawn(async move { a.allocate_async().await })
    };

    // Wait until both waiters have incremented `waiting` (parked).
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while arena.waiting().load(Ordering::SeqCst) < 2 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "waiters did not park during provisioning"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // Unblock `provider(ring 1)`. Neither `b0` nor `b1` is freed!
    release.wait();

    // Both parked waiters MUST wake via `wake_for_expand` and claim slots on ring 1.
    let a1 = timeout(Duration::from_secs(2), w1)
        .await
        .expect("waiter 1 stalled after expansion")
        .unwrap();
    let a2 = timeout(Duration::from_secs(2), w2)
        .await
        .expect("waiter 2 stalled after expansion")
        .unwrap();

    done_tx.send(()).unwrap();
    prov_thread.join().unwrap();
    drop((b0, a1, a2));
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[tokio::test]
async fn elastic_fixed_async_auto_spill_and_non_clone_custom_waiter() {
    // 1. Auto-spill releases the arena slot immediately and wakes a parked waiter.
    let spill_arena = ElasticFixedArena::with_slot_capacity(nz(1), nz(32), nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .auto_spill()
        .build_async()
        .unwrap();

    let mut b0 = spill_arena.allocate_async().await;
    let b1 = spill_arena.allocate_async().await;
    assert_eq!(spill_arena.metrics().active_rings, 2);

    let a_wait = spill_arena.clone();
    let waiter = tokio::spawn(async move { a_wait.allocate_async().await });
    tokio::task::yield_now().await;
    assert!(!waiter.is_finished());

    // Overflowing `b0` spills to heap and releases its arena slot -> wakes waiter!
    b0.put_bytes(0xAA, 64);
    let b2 = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("auto-spill should wake parked waiter")
        .unwrap();
    assert_eq!(spill_arena.metrics().spills, 1);
    drop((b0, b1, b2));
    assert_eq!(spill_arena.metrics().bytes_live, 0);

    // 2. Non-`Clone` custom waiter: `.clone()` must stay `AsyncElasticFixedArena<NonCloneWaiter>`.
    let wakes = Arc::new(AtomicUsize::new(0));
    let arena = ElasticFixedArena::with_slot_capacity(nz(1), nz(32), nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build_async_with(NonCloneWaiter {
            inner: NotifyWaiters::new(1),
            wakes: Arc::clone(&wakes),
        })
        .unwrap();

    let cloned = arena.clone();
    let x0 = arena.allocate_async().await;
    let x1 = cloned.allocate_async().await;
    drop((x0, x1));
    assert!(wakes.load(Ordering::SeqCst) >= 2);
}

#[tokio::test]
async fn elastic_buddy_async_scales_max_order_and_handles_request_too_large() {
    // Ring 0: 1024B (max_order 1), Ring 1: 2048B (max_order 2).
    // `NotifyWaiters` must be sized for order 2 (not base ring's order 1).
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    let arena = ElasticBuddyArena::builder(geo, nz(2))
        .expansion_coefficient(2.0)
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build_async()
        .unwrap();

    // Exceeds max_ring_size (2048) -> fails fast without parking.
    let err = timeout(Duration::from_secs(1), arena.allocate_async(nz(4096)))
        .await
        .expect("RequestTooLarge must not park")
        .unwrap_err();
    assert!(matches!(err, AllocError::RequestTooLarge));

    // Request 2048B expands ring 1 and succeeds.
    let big0 = arena.allocate_async(nz(2048)).await.unwrap();
    assert_eq!(arena.metrics().active_rings, 2);

    // Second 2048B request parks at order 2 (ring 0 is too small, ring 1 is full).
    let a_wait = arena.clone();
    let waiter = tokio::spawn(async move { a_wait.allocate_async(nz(2048)).await.unwrap() });
    tokio::task::yield_now().await;
    assert!(!waiter.is_finished());

    // Dropping `big0` releases order 2 -> wakes waiter AND quiesces/drops ring 1;
    // woken waiter retries, re-expands ring 1, and claims 2048B cleanly!
    drop(big0);
    let big1 = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("order-2 waiter should wake and re-expand ring 1")
        .unwrap();
    assert_eq!(big1.capacity(), 2048);
    drop(big1);

    let m = arena.metrics();
    assert_eq!(m.bytes_live, 0);
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.drops, 2);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn elastic_buddy_async_wakes_waiters_on_expand_and_split() {
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 {
            entered_cb.wait();
            release_cb.wait();
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    // Ring 0: 1024B (2 x 512B), Ring 1: 2048B (4 x 512B).
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(2))
            .expansion_coefficient(2.0)
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    let b0 = arena.allocate(nz(512)).unwrap(); // 50% -> stays at 1 ring

    // T_prov claims remaining 512B on ring 0 (100% >= 80%) and blocks inside
    // `provider(ring 1)` while holding its buffer.
    let prov_arena = arena.clone();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let prov_thread = std::thread::spawn(move || {
        let b1 = prov_arena.allocate(nz(512)).unwrap();
        done_rx.recv().unwrap();
        drop(b1);
    });

    entered.wait();

    // Two order-0 (512B) waiters park while ring 1 is `Provisioning`.
    let w1 = {
        let a = arena.clone();
        tokio::spawn(async move { a.allocate_async(nz(512)).await.unwrap() })
    };
    let w2 = {
        let a = arena.clone();
        tokio::spawn(async move { a.allocate_async(nz(512)).await.unwrap() })
    };

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while arena.waiting().load(Ordering::SeqCst) < 2 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "buddy waiters did not park during provisioning"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // Unblock ring 1 (2048B). Neither `b0` nor `b1` is freed!
    // Waiter 1 wakes via `wake_for_expand`, splits 2048 -> 1024 -> 512, and
    // cascades `wake_for_split` to wake Waiter 2!
    release.wait();

    let a1 = timeout(Duration::from_secs(2), w1)
        .await
        .expect("buddy waiter 1 stalled after expansion")
        .unwrap();
    let a2 = timeout(Duration::from_secs(2), w2)
        .await
        .expect("buddy waiter 2 stalled after split cascade")
        .unwrap();

    done_tx.send(()).unwrap();
    prov_thread.join().unwrap();
    drop((b0, a1, a2));
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[tokio::test]
async fn elastic_buddy_async_auto_spill_and_non_clone_waiter() {
    let wakes = Arc::new(AtomicUsize::new(0));
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    let arena = ElasticBuddyArena::builder(geo, nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .auto_spill()
        .build_async_with(NonCloneWaiter {
            inner: NotifyWaiters::new(2),
            wakes: Arc::clone(&wakes),
        })
        .unwrap();

    let cloned = arena.clone();
    let mut b0 = arena.allocate_async(nz(1024)).await.unwrap();
    let b1 = cloned.allocate_async(nz(1024)).await.unwrap();

    let a_wait = cloned.clone();
    let waiter = tokio::spawn(async move { a_wait.allocate_async(nz(1024)).await.unwrap() });
    tokio::task::yield_now().await;
    assert!(!waiter.is_finished());

    // Spill `b0` to heap -> frees ring 0 block and wakes waiter.
    b0.put_bytes(0xBB, 2048);
    let b2 = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("buddy auto-spill should wake parked waiter")
        .unwrap();
    assert_eq!(arena.metrics().spills, 1);
    drop((b0, b1, b2));
    assert!(wakes.load(Ordering::SeqCst) >= 2);
}

#[cfg(feature = "hazmat-raw-access")]
#[tokio::test]
async fn hazmat_async_raw_elastic_fixed_and_buddy() {
    // 1. AsyncRawElasticFixedArena with custom provider + ring_meta + InitPolicy::Zero.
    let fixed_provider = |spec: RingSpec| -> Result<_, BuildError> {
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: spec.ring_index as u32,
        })
    };
    let fixed = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
            .policy(fast_policy())
            .init_policy(InitPolicy::Zero)
            .page_size(PageSize::Unknown)
            .with_provider(fixed_provider)
    }
    .hazmat_raw_access()
    .build_async()
    .unwrap();

    let r0 = fixed.raw_alloc_async().await;
    assert_eq!(r0.ring_meta::<u32>(), Some(&0u32));
    let mut r1 = fixed.raw_alloc_async().await;
    assert_eq!(r1.ring_meta::<u32>(), Some(&1u32));

    let f_wait = fixed.clone();
    let waiter = tokio::spawn(async move { f_wait.raw_alloc_async().await });
    tokio::task::yield_now().await;
    assert!(!waiter.is_finished());

    // Write and freeze r1, then drop r0 to wake waiter.
    unsafe {
        core::ptr::copy_nonoverlapping(b"raw-ok".as_ptr(), r1.as_mut_ptr(), 6);
    }
    let frozen = unsafe { r1.freeze(0..6) }.unwrap();
    assert_eq!(&frozen[..], b"raw-ok");
    drop(r0);

    let r2 = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("raw fixed waiter should wake")
        .unwrap();
    drop((r2, frozen));
    assert_eq!(fixed.metrics().bytes_live, 0);

    // 2. AsyncRawElasticBuddyArena with expansion_coefficient > 1.0 + RequestTooLarge + ring_meta.
    let buddy_provider = |spec: RingSpec| -> Result<_, BuildError> {
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: spec.ring_index as u64,
        })
    };
    let geo = BuddyGeometry::exact(nz(512), nz(256)).unwrap();
    let buddy = unsafe {
        ElasticBuddyArena::builder(geo, nz(2))
            .expansion_coefficient(2.0) // ring 0: 512B, ring 1: 1024B
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(buddy_provider)
    }
    .hazmat_raw_access()
    .build_async()
    .unwrap();

    assert!(matches!(
        buddy.raw_alloc_async(nz(2048)).await,
        Err(AllocError::RequestTooLarge)
    ));

    let br0 = buddy.raw_alloc_async(nz(1024)).await.unwrap();
    assert_eq!(br0.ring_meta::<u64>(), Some(&1u64));

    let b_wait = buddy.clone();
    let b_waiter = tokio::spawn(async move { b_wait.raw_alloc_async(nz(1024)).await.unwrap() });
    tokio::task::yield_now().await;
    assert!(!b_waiter.is_finished());

    drop(br0);
    let br1 = timeout(Duration::from_secs(2), b_waiter)
        .await
        .expect("raw buddy waiter should wake")
        .unwrap();
    assert_eq!(br1.capacity(), 1024);
    drop(br1);
    assert_eq!(buddy.metrics().bytes_live, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn elastic_buddy_async_scaled_higher_order_waiter_wakes_on_intermediate_expand() {
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 {
            entered_cb.wait();
            release_cb.wait();
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    // Ring 0: 1024B (order 1), Ring 1: 2048B (order 2), Ring 2: 4096B (order 3).
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(3))
            .expansion_coefficient(2.0)
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    // T_prov triggers expansion of intermediate Ring 1 (2048B) and holds it.
    let prov_arena = arena.clone();
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let prov_thread = std::thread::spawn(move || {
        let b1 = prov_arena.allocate(nz(2048)).unwrap();
        done_rx.recv().unwrap();
        drop(b1);
    });

    entered.wait();

    // T_wait requests 4096B (order 3, only satisfiable on Ring 2) while Ring 1
    // is `Provisioning` -> observes `AlreadyProvisioning` and parks at order 3.
    let a_wait = arena.clone();
    let waiter = tokio::spawn(async move { a_wait.allocate_async(nz(4096)).await.unwrap() });

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while arena.waiting().load(Ordering::SeqCst) < 1 {
        assert!(
            tokio::time::Instant::now() < deadline,
            "order-3 waiter did not park during ring 1 provisioning"
        );
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // Release Ring 1; `T_prov` keeps its 2048B block alive. `wake_for_expand`
    // MUST wake up to `global_max_order` (3) so `waiter` wakes and expands Ring 2.
    release.wait();

    let big = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("order-3 waiter deadlocked after intermediate ring 1 expanded")
        .unwrap();
    assert_eq!(big.capacity(), 4096);
    assert_eq!(arena.metrics().active_rings, 3);

    done_tx.send(()).unwrap();
    prov_thread.join().unwrap();
    drop(big);
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn elastic_fixed_async_wakes_waiter_on_provision_error_panic_and_no_oom_livelock() {
    // 1. Transient provider `Err` during `Provisioning` wakes parked waiter.
    for panic_mode in [false, true] {
        let entered = Arc::new(std::sync::Barrier::new(2));
        let release = Arc::new(std::sync::Barrier::new(2));
        let ring1_attempts = Arc::new(AtomicUsize::new(0));
        let entered_cb = Arc::clone(&entered);
        let release_cb = Arc::clone(&release);
        let attempts_cb = Arc::clone(&ring1_attempts);

        let provider = move |spec: RingSpec| -> Result<_, BuildError> {
            if spec.ring_index == 1 {
                let attempt = attempts_cb.fetch_add(1, Ordering::SeqCst);
                if attempt == 0 {
                    entered_cb.wait();
                    release_cb.wait();
                    if panic_mode {
                        panic!("simulated transient ring 1 provider panic");
                    }
                    return Err(BuildError::OutOfMemory);
                }
            }
            let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
            let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
            let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
            Ok(RingRegion {
                ptr,
                len: spec.total_size,
                dealloc: HeapDealloc::new(layout),
                meta: (),
            })
        };

        let arena = unsafe {
            ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
                .policy(fast_policy())
                .page_size(PageSize::Unknown)
                .with_provider(provider)
        }
        .build_async()
        .unwrap();

        let b0 = arena.allocate().unwrap(); // 50% -> stays on 1 ring

        let prov_arena = arena.clone();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let prov_thread = std::thread::spawn(move || {
            let res =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prov_arena.allocate()));
            done_rx.recv().unwrap();
            drop(res);
        });

        entered.wait();

        // Waiter observes `AlreadyProvisioning` on ring 1 and parks.
        let a_wait = arena.clone();
        let waiter = tokio::spawn(async move { a_wait.allocate_async().await });
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        while arena.waiting().load(Ordering::SeqCst) < 1 {
            assert!(tokio::time::Instant::now() < deadline);
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        // Unblock attempt 0 (returns `Err` or panics). Waiter MUST wake via
        // `ProvisionGuard` abort hook, retry provisioning (attempt 1 succeeds!),
        // and acquire a slot even while `b0` and `b1` stay held.
        release.wait();

        let acquired = timeout(Duration::from_secs(2), waiter)
            .await
            .expect("waiter deadlocked after provisioning abort")
            .unwrap();
        assert!(ring1_attempts.load(Ordering::SeqCst) >= 2);

        done_tx.send(()).unwrap();
        prov_thread.join().unwrap();
        drop((b0, acquired));
        assert_eq!(arena.metrics().bytes_live, 0);
    }

    // 2. Permanent OOM must NOT busy-spin livelock across parked waiters.
    let oom_calls = Arc::new(AtomicUsize::new(0));
    let oom_calls_cb = Arc::clone(&oom_calls);
    let oom_provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index >= 1 {
            oom_calls_cb.fetch_add(1, Ordering::SeqCst);
            return Err(BuildError::OutOfMemory);
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };
    let oom_arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(oom_provider)
    }
    .build_async()
    .unwrap();
    let pin = oom_arena.allocate().unwrap(); // ring 0 full, ring 1 fails OOM
    let w1 = {
        let a = oom_arena.clone();
        tokio::spawn(async move { a.allocate_async().await })
    };
    let w2 = {
        let a = oom_arena.clone();
        tokio::spawn(async move { a.allocate_async().await })
    };
    tokio::time::sleep(Duration::from_millis(50)).await;
    let calls_before_free = oom_calls.load(Ordering::SeqCst);
    // Bounded retries only (no spin-loop livelock).
    assert!(
        calls_before_free <= 16,
        "permanent OOM livelocked: {calls_before_free} provider calls in 50ms"
    );
    drop(pin);
    w1.abort();
    w2.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn elastic_buddy_async_wakes_waiter_on_provision_abort() {
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let ring1_attempts = Arc::new(AtomicUsize::new(0));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);
    let attempts_cb = Arc::clone(&ring1_attempts);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 {
            let attempt = attempts_cb.fetch_add(1, Ordering::SeqCst);
            if attempt == 0 {
                entered_cb.wait();
                release_cb.wait();
                return Err(BuildError::OutOfMemory);
            }
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    // Ring 0: 1024B, Ring 1: 2048B, Ring 2: 4096B.
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(3))
            .expansion_coefficient(2.0)
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    let prov_arena = arena.clone();
    let prov_thread = std::thread::spawn(move || {
        // Attempt 0 fails OOM -> `FullAt` returns `ArenaFull`.
        assert!(matches!(
            prov_arena.allocate(nz(2048)),
            Err(AllocError::ArenaFull)
        ));
    });

    entered.wait();

    // Order-3 (4096B) waiter sees `AlreadyProvisioning` on ring 1 and parks.
    let a_wait = arena.clone();
    let waiter = tokio::spawn(async move { a_wait.allocate_async(nz(4096)).await.unwrap() });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while arena.waiting().load(Ordering::SeqCst) < 1 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // Release attempt 0 (`Err(OutOfMemory)`) -> abort hook wakes order-3 waiter
    // -> waiter expands ring 1 (attempt 1 succeeds) + ring 2 and gets 4096B!
    release.wait();

    let big = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("buddy order-3 waiter deadlocked after ring 1 provision abort")
        .unwrap();
    assert_eq!(big.capacity(), 4096);
    prov_thread.join().unwrap();
    drop(big);
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[test]
fn auto_spill_with_panicking_waiter_commits_heap_state_before_unwind() {
    use core::sync::atomic::AtomicBool;

    struct PanicOnWake {
        inner: NotifyWaiters,
        panic_armed: Arc<AtomicBool>,
    }

    impl Waiter for PanicOnWake {
        type Registration = <NotifyWaiters as Waiter>::Registration;

        fn register(&self) -> Self::Registration {
            Waiter::register(&self.inner)
        }

        fn wake(&self) {
            if self.panic_armed.swap(false, Ordering::SeqCst) {
                panic!("simulated panic in Waiter::wake during spill release");
            }
            Waiter::wake(&self.inner);
        }
    }

    let panic_armed = Arc::new(AtomicBool::new(false));
    let arena = ElasticFixedArena::with_slot_capacity(nz(2), nz(16), nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .auto_spill()
        .build_async_with(PanicOnWake {
            inner: NotifyWaiters::new(1),
            panic_armed: Arc::clone(&panic_armed),
        })
        .unwrap();

    // Fill ring 0 (2 slots) -> expand ring 1, take a buffer on ring 1, then
    // drop ring 0 slots (`1/2 = 50% < 75%`) so ring 1 enters `Quiescing`.
    let b0 = arena.allocate().unwrap();
    let b1 = arena.allocate().unwrap();
    let mut b_r1 = arena.allocate().unwrap();
    b_r1.put_slice(&[0xABu8; 16]);
    drop((b0, b1));
    assert_eq!(arena.metrics().quiescing_rings, 1);

    // Arm panic on the waiter wake triggered by `do_spill`'s `owner.release`.
    panic_armed.store(true, Ordering::SeqCst);
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        b_r1.put_u8(0xCD);
    }));
    assert!(panicked.is_err());

    // Ring 1's backing memory was released & deallocated during unwind, yet
    // `b_r1` MUST already be heap-backed so further writes and freeze are sound.
    assert!(b_r1.is_spilled());
    assert_eq!(arena.metrics().drops, 1);
    assert_eq!(arena.metrics().bytes_live, 0);

    b_r1.put_slice(b"after-unwind");
    let frozen = b_r1.freeze();
    assert_eq!(&frozen[..16], &[0xABu8; 16]);
    assert_eq!(&frozen[16..], b"after-unwind");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slow_dealloc_blocks_slot_reuse_to_enforce_max_rings_and_wakes_async_waiter() {
    let dealloc_entered = Arc::new(std::sync::Barrier::new(2));
    let dealloc_release = Arc::new(std::sync::Barrier::new(2));
    let live_regions = Arc::new(AtomicUsize::new(0));
    let peak_regions = Arc::new(AtomicUsize::new(0));

    struct SlowDealloc {
        ring_idx: usize,
        layout: Layout,
        live_regions: Arc<AtomicUsize>,
        entered: Option<Arc<std::sync::Barrier>>,
        release: Option<Arc<std::sync::Barrier>>,
    }

    unsafe impl crate::Dealloc for SlowDealloc {
        unsafe fn dealloc(self, ptr: *mut u8, _len: usize) {
            if self.ring_idx == 1
                && let (Some(entered), Some(release)) = (self.entered, self.release)
            {
                entered.wait();
                release.wait();
            }
            self.live_regions.fetch_sub(1, Ordering::SeqCst);
            unsafe { alloc::alloc::dealloc(ptr, self.layout) };
        }
    }

    let entered_cb = Arc::clone(&dealloc_entered);
    let release_cb = Arc::clone(&dealloc_release);
    let live_cb = Arc::clone(&live_regions);
    let peak_cb = Arc::clone(&peak_regions);
    let ring1_gen = Arc::new(AtomicUsize::new(0));
    let gen_cb = Arc::clone(&ring1_gen);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        let now_live = live_cb.fetch_add(1, Ordering::SeqCst) + 1;
        peak_cb.fetch_max(now_live, Ordering::SeqCst);
        assert!(
            now_live <= 2,
            "max_rings = 2 exceeded: {now_live} live backing regions simultaneously"
        );
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        let pause = spec.ring_index == 1 && gen_cb.fetch_add(1, Ordering::SeqCst) == 0;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: SlowDealloc {
                ring_idx: spec.ring_index,
                layout,
                live_regions: Arc::clone(&live_cb),
                entered: pause.then(|| Arc::clone(&entered_cb)),
                release: pause.then(|| Arc::clone(&release_cb)),
            },
            meta: (),
        })
    };

    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    // Fill ring 0 -> expand ring 1 (gen 0), pin ring 1, then drop ring 0 -> ring 1 quiesces.
    let b0 = arena.allocate().unwrap();
    let b1 = arena.allocate().unwrap();
    let r1_pin = arena.allocate().unwrap();
    drop((b0, b1));
    assert_eq!(arena.metrics().quiescing_rings, 1);

    // Drop `r1_pin` on an OS thread so ring 1 (gen 0) enters `SlowDealloc` and blocks.
    let drop_thread = std::thread::spawn(move || drop(r1_pin));
    dealloc_entered.wait();

    // Fill ring 0 completely while ring 1 (gen 0) is STILL inside `SlowDealloc`.
    // Sync `allocate()` must refuse to reuse slot 1 (`ArenaFull`) rather than
    // provisioning a 3rd backing region while gen 0 is still deallocating!
    let c0 = arena.allocate().unwrap();
    let c1 = arena.allocate().unwrap();
    assert!(matches!(arena.allocate(), Err(AllocError::ArenaFull)));
    assert_eq!(live_regions.load(Ordering::SeqCst), 2);
    assert_eq!(peak_regions.load(Ordering::SeqCst), 2);

    // Async waiter parks while slot 1 is still deallocating.
    let a_wait = arena.clone();
    let waiter = tokio::spawn(async move { a_wait.allocate_async().await });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while arena.waiting().load(Ordering::SeqCst) < 1 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // Release gen 0's `SlowDealloc`. Neither `c0` nor `c1` is freed!
    // `RingDropHook::drop` marks teardown complete and wakes `waiter`, which
    // now provisions ring 1 (gen 1) while never exceeding 2 live regions.
    dealloc_release.wait();
    drop_thread.join().unwrap();

    let c2 = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("async waiter stalled after slow Dealloc completed")
        .unwrap();
    assert_eq!(peak_regions.load(Ordering::SeqCst), 2);
    assert_eq!(arena.metrics().expansions, 2);

    drop((c0, c1, c2));
    drop(arena);
    assert_eq!(live_regions.load(Ordering::SeqCst), 0);
}

/// Buddy waiter that panics on EVERY `wake()` call, verifying allocation
/// rollback reclaims the claimed block without re-invoking `wake()` and
/// triggering a double-panic abort.
struct AlwaysPanicBuddyWaiter {
    inner: NotifyWaiters,
}

impl AlwaysPanicBuddyWaiter {
    fn new(orders: usize) -> Self {
        Self {
            inner: NotifyWaiters::new(orders),
        }
    }
}

impl BuddyWaiter for AlwaysPanicBuddyWaiter {
    type Registration = ForwardingReg<<NotifyWaiters as BuddyWaiter>::Registration>;

    fn register(&self, min_order: usize) -> Self::Registration {
        ForwardingReg(<NotifyWaiters as BuddyWaiter>::register(
            &self.inner,
            min_order,
        ))
    }

    fn wake(&self, _available_order: usize) {
        panic!("simulated always-panicking BuddyWaiter::wake");
    }
}

#[test]
fn panicking_split_wake_releases_claimed_buddy_block_and_live_count() {
    let geo = BuddyGeometry::exact(nz(4096), nz(512)).unwrap();
    let arena = ElasticBuddyArena::builder(geo, nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build_async_with(AlwaysPanicBuddyWaiter::new(geo.max_order() + 1))
        .unwrap();

    // Simulate a parked waiter so `wake_for_split` invokes `BuddyWaiter::wake`.
    arena.waiting().fetch_add(1, Ordering::SeqCst);
    let unwound =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| arena.allocate(nz(512))));
    arena.waiting().fetch_sub(1, Ordering::SeqCst);

    assert!(unwound.is_err(), "expected split wake panic");
    let m = arena.metrics();
    assert_eq!(m.bytes_live, 0, "claimed block leaked live bytes on unwind");
    assert_eq!(
        m.largest_free_block, 4096,
        "claimed block was not released and coalesced on unwind"
    );
    assert_eq!(m.allocations_ok, 1);
    assert_eq!(m.frees, 1);

    // Note: `full` is dropped while `waiting == 0`, so `Buffer::drop` does not
    // invoke `AlwaysPanicBuddyWaiter::wake`? Actually `ArenaRef::release` always
    // calls `wake_handle.wake(final_order)`, so use `catch_unwind` on drop or
    // verify allocation succeeds before dropping under `catch_unwind`.
    let full = arena.allocate(nz(4096)).unwrap();
    assert_eq!(full.capacity(), 4096);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(full)));
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[cfg(feature = "hazmat-raw-access")]
#[test]
fn panicking_split_wake_releases_claimed_raw_buddy_region_and_live_count() {
    let geo = BuddyGeometry::exact(nz(4096), nz(512)).unwrap();
    let arena = ElasticBuddyArena::builder(geo, nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .hazmat_raw_access()
        .build_async_with(AlwaysPanicBuddyWaiter::new(geo.max_order() + 1))
        .unwrap();

    arena.waiting().fetch_add(1, Ordering::SeqCst);
    let unwound =
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| arena.raw_alloc(nz(512))));
    arena.waiting().fetch_sub(1, Ordering::SeqCst);

    assert!(unwound.is_err(), "expected split wake panic");
    let m = arena.metrics();
    assert_eq!(
        m.bytes_live, 0,
        "raw buddy block leaked live bytes on unwind"
    );
    assert_eq!(
        m.largest_free_block, 4096,
        "raw buddy block was not released and coalesced on unwind"
    );
    assert_eq!(m.allocations_ok, 1);
    assert_eq!(m.frees, 1);

    let full = arena.raw_alloc(nz(4096)).unwrap();
    assert_eq!(full.capacity(), 4096);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(full)));
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[cfg(feature = "hazmat-raw-access")]
#[test]
fn raw_region_drop_releases_ring_owner_when_release_waiter_panics() {
    let geo = BuddyGeometry::exact(nz(4096), nz(512)).unwrap();
    let arena = ElasticBuddyArena::builder(geo, nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .hazmat_raw_access()
        .build_async_with(AlwaysPanicBuddyWaiter::new(geo.max_order() + 1))
        .unwrap();

    // Fill ring 0 (4096B) and expand ring 1 (4096B).
    let r0 = arena.raw_alloc(nz(4096)).unwrap();
    let r1 = arena.raw_alloc(nz(4096)).unwrap();
    assert_eq!(arena.metrics().active_rings, 2);

    // Release `r0` (panicking waiter caught): ring 0 frees; ring 1 may stay
    // active until quiesce. Then drop `r1` (panicking waiter caught) and drop
    // `arena`: if `RawRegion::drop` leaked `owner`, Miri detects the leaked
    // ring backing allocation and `drops` never increments!
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(r0)));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(r1)));
    assert_eq!(arena.metrics().bytes_live, 0);
    drop(arena);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn provider_panic_rollback_wakes_parked_async_waiter_after_publishing_slot() {
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let ring1_calls = Arc::new(AtomicUsize::new(0));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);
    let calls_cb = Arc::clone(&ring1_calls);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 {
            if calls_cb.fetch_add(1, Ordering::SeqCst) == 0 {
                entered_cb.wait();
                release_cb.wait();
                panic!("simulated provider panic during preemptive expand");
            }
            // Subsequent attempts fail OOM so the parked waiter can ONLY
            // succeed once `ClaimedSlotGuard::drop` returns slot 0 and wakes it.
            return Err(BuildError::OutOfMemory);
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    // Thread claims slot 0 and enters preemptive expansion of ring 1.
    let prov_arena = arena.clone();
    let prov_thread = std::thread::spawn(move || {
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prov_arena.allocate()));
        assert!(res.is_err());
    });
    entered.wait();

    // Async waiter sees ring 0 full + ring 1 `Provisioning` and parks.
    let wait_arena = arena.clone();
    let waiter = tokio::spawn(async move { wait_arena.allocate_async().await });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while arena.waiting().load(Ordering::SeqCst) < 1 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // Unblock the panicking provider: `ClaimedSlotGuard::drop` returns slot 0
    // and wakes `waiter` after publishing the slot to the bitmap.
    release.wait();
    prov_thread.join().unwrap();

    let buf = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("parked async waiter stranded after rollback")
        .unwrap();
    drop(buf);
    assert_eq!(arena.metrics().bytes_live, 0);
}

struct AlwaysPanicFixedWaiter {
    inner: NotifyWaiters,
    wakes: Arc<AtomicUsize>,
}

impl AlwaysPanicFixedWaiter {
    fn new() -> Self {
        Self {
            inner: NotifyWaiters::new(1),
            wakes: Arc::new(AtomicUsize::new(0)),
        }
    }
}

impl Waiter for AlwaysPanicFixedWaiter {
    type Registration = <NotifyWaiters as Waiter>::Registration;

    fn register(&self) -> Self::Registration {
        Waiter::register(&self.inner)
    }

    fn wake(&self) {
        self.wakes.fetch_add(1, Ordering::SeqCst);
        panic!("custom fixed waiter panic");
    }
}

#[test]
fn unwind_buffer_release_contains_secondary_waiter_panic_fixed() {
    let waiter = AlwaysPanicFixedWaiter::new();
    let wakes = Arc::clone(&waiter.wakes);
    let arena = ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build_async_with(waiter)
        .unwrap();

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _b0 = arena.allocate().unwrap();
        let _b1 = arena.allocate().unwrap();
        panic!("primary fixed unwind");
    }));
    let payload = res.expect_err("primary panic must propagate without double-panic abort");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"primary fixed unwind")
    );
    assert!(wakes.load(Ordering::SeqCst) >= 2);
    assert_eq!(arena.metrics().bytes_live, 0);

    // Capacity was published before wake containment, so reuse works.
    let reused = arena.allocate().unwrap();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(reused)));
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[test]
fn unwind_buffer_release_contains_secondary_waiter_panic_buddy() {
    let geo = BuddyGeometry::exact(nz(4096), nz(512)).unwrap();
    let arena = ElasticBuddyArena::builder(geo, nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build_async_with(AlwaysPanicBuddyWaiter::new(geo.max_order() + 1))
        .unwrap();

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _b0 = arena.allocate(nz(4096)).unwrap();
        let _b1 = arena.allocate(nz(4096)).unwrap();
        panic!("primary buddy unwind");
    }));
    let payload = res.expect_err("primary panic must propagate without double-panic abort");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"primary buddy unwind")
    );
    assert_eq!(arena.metrics().bytes_live, 0);

    let reused = arena.allocate(nz(4096)).unwrap();
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(reused)));
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[test]
fn unwind_provision_rollback_contains_secondary_waiter_panic_fixed() {
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let panic_ring1 = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);
    let panic_cb = Arc::clone(&panic_ring1);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 && panic_cb.swap(false, Ordering::SeqCst) {
            entered_cb.wait();
            release_cb.wait();
            panic!("fixed provider panic");
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    let waiter = AlwaysPanicFixedWaiter::new();
    let wakes = Arc::clone(&waiter.wakes);
    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async_with(waiter)
    .unwrap();

    // Claim slot 0 (which triggers preemptive expansion of ring 1) on another
    // thread while keeping `waiting > 0` and triggering `provisioning_contention`.
    let prov_arena = arena.clone();
    let prov = std::thread::spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prov_arena.allocate()))
    });
    entered.wait();

    // Mark an active async waiter and observe `AlreadyProvisioning` so
    // `ProvisionGuard::drop` runs `on_abort` -> `AlwaysPanicFixedWaiter::wake`.
    arena.waiting().fetch_add(1, Ordering::SeqCst);
    assert!(arena.allocate().is_err());

    release.wait();
    let res = prov.join().unwrap();
    arena.waiting().fetch_sub(1, Ordering::SeqCst);

    let payload = res.expect_err("provider panic must propagate without double-panic abort");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"fixed provider panic")
    );
    assert!(wakes.load(Ordering::SeqCst) >= 1);
    assert_eq!(arena.metrics().bytes_live, 0);

    // Slot 1 returned to Empty and can now be provisioned cleanly.
    let b0 = arena.allocate().unwrap();
    let b1 = arena.allocate().unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0)));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b1)));
}

#[test]
fn unwind_provision_rollback_contains_secondary_waiter_panic_buddy() {
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let panic_ring1 = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);
    let panic_cb = Arc::clone(&panic_ring1);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 && panic_cb.swap(false, Ordering::SeqCst) {
            entered_cb.wait();
            release_cb.wait();
            panic!("buddy provider panic");
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    let geo = BuddyGeometry::exact(nz(4096), nz(4096)).unwrap();
    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(2))
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async_with(AlwaysPanicBuddyWaiter::new(geo.max_order() + 1))
    .unwrap();

    let prov_arena = arena.clone();
    let prov = std::thread::spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            prov_arena.allocate(nz(4096))
        }))
    });
    entered.wait();

    arena.waiting().fetch_add(1, Ordering::SeqCst);
    assert!(arena.allocate(nz(4096)).is_err());

    release.wait();
    let res = prov.join().unwrap();
    arena.waiting().fetch_sub(1, Ordering::SeqCst);

    let payload = res.expect_err("provider panic must propagate without double-panic abort");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"buddy provider panic")
    );
    assert_eq!(arena.metrics().bytes_live, 0);

    let b0 = arena.allocate(nz(4096)).unwrap();
    let b1 = arena.allocate(nz(4096)).unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0)));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b1)));
}

struct BarrierDealloc {
    layout: Layout,
    entered: Option<Arc<std::sync::Barrier>>,
    release: Option<Arc<std::sync::Barrier>>,
}

unsafe impl crate::Dealloc for BarrierDealloc {
    unsafe fn dealloc(self, ptr: *mut u8, _len: usize) {
        if let Some(entered) = self.entered {
            entered.wait();
        }
        if let Some(release) = self.release {
            release.wait();
        }
        unsafe { alloc::alloc::dealloc(ptr, self.layout) };
    }
}

#[test]
fn unwind_ring_teardown_contains_secondary_waiter_panic_fixed() {
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let armed = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);
    let armed_cb = Arc::clone(&armed);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        let dealloc = if spec.ring_index == 1 && armed_cb.swap(false, Ordering::SeqCst) {
            BarrierDealloc {
                layout,
                entered: Some(Arc::clone(&entered_cb)),
                release: Some(Arc::clone(&release_cb)),
            }
        } else {
            BarrierDealloc {
                layout,
                entered: None,
                release: None,
            }
        };
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc,
            meta: (),
        })
    };

    let waiter = AlwaysPanicFixedWaiter::new();
    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async_with(waiter)
    .unwrap();

    // Fill ring 0 (2/2 -> preemptively expands ring 1) and pin ring 1 with `b1`.
    let b0_a = arena.allocate().unwrap();
    let b0_b = arena.allocate().unwrap();
    let b1 = arena.allocate().unwrap();
    assert_eq!(arena.metrics().active_rings, 2);

    // Drop ring 0's allocations so utilization is 1/2 (50% < 75%), moving
    // ring 1 to `Quiescing` while `b1` keeps it alive.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0_a)));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0_b)));
    assert_eq!(arena.metrics().quiescing_rings, 1);

    // Dropping `b1` triggers `AlwaysPanicFixedWaiter::wake` in release, which
    // begins unwinding and drops the last `RingArc<ManagedRing>` for ring 1.
    // `RingDropHook::drop` then runs `TeardownWake::wake_if_waiting` while
    // already unwinding; secondary waiter panic must be contained.
    let dropper = std::thread::spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b1)))
    });
    entered.wait();

    // While ring 1 is inside `Dealloc`, fill ring 0 and trigger
    // `ExpandOutcome::Draining` so `teardown_contention` is armed with `waiting > 0`.
    let b0_1 = arena.allocate().unwrap();
    let b0_2 = arena.allocate().unwrap();
    arena.waiting().fetch_add(1, Ordering::SeqCst);
    assert!(arena.allocate().is_err());

    release.wait();
    let res = dropper.join().unwrap();
    arena.waiting().fetch_sub(1, Ordering::SeqCst);
    assert!(
        res.is_err(),
        "unwind must complete without double-panic abort"
    );

    // Teardown published completion; slot 1 can now expand again.
    let b1_again = arena.allocate().unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0_1)));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0_2)));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b1_again)));
}

#[test]
fn unwind_ring_teardown_contains_secondary_waiter_panic_buddy() {
    let entered = Arc::new(std::sync::Barrier::new(2));
    let release = Arc::new(std::sync::Barrier::new(2));
    let armed = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let entered_cb = Arc::clone(&entered);
    let release_cb = Arc::clone(&release);
    let armed_cb = Arc::clone(&armed);

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        let dealloc = if spec.ring_index == 1 && armed_cb.swap(false, Ordering::SeqCst) {
            BarrierDealloc {
                layout,
                entered: Some(Arc::clone(&entered_cb)),
                release: Some(Arc::clone(&release_cb)),
            }
        } else {
            BarrierDealloc {
                layout,
                entered: None,
                release: None,
            }
        };
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc,
            meta: (),
        })
    };

    let geo = BuddyGeometry::exact(nz(8192), nz(4096)).unwrap();
    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(2))
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async_with(AlwaysPanicBuddyWaiter::new(geo.max_order() + 1))
    .unwrap();

    // Fill ring 0 (8192/8192 -> expands ring 1) and pin ring 1 with `b1`.
    let b0_a = arena.allocate(nz(4096)).unwrap();
    let b0_b = arena.allocate(nz(4096)).unwrap();
    let b1 = arena.allocate(nz(4096)).unwrap();
    assert_eq!(arena.metrics().active_rings, 2);

    // Drop ring 0's blocks so utilization is 4096/8192 (50% < 75%), moving
    // ring 1 to `Quiescing` while `b1` keeps it alive.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0_a)));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0_b)));
    assert_eq!(arena.metrics().quiescing_rings, 1);

    let dropper = std::thread::spawn(move || {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b1)))
    });
    entered.wait();

    let b0_1 = arena.allocate(nz(4096)).unwrap();
    let b0_2 = arena.allocate(nz(4096)).unwrap();
    arena.waiting().fetch_add(1, Ordering::SeqCst);
    assert!(arena.allocate(nz(4096)).is_err());

    release.wait();
    let res = dropper.join().unwrap();
    arena.waiting().fetch_sub(1, Ordering::SeqCst);
    assert!(
        res.is_err(),
        "unwind must complete without double-panic abort"
    );

    let b1_again = arena.allocate(nz(4096)).unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0_1)));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b0_2)));
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(b1_again)));
}

#[test]
fn unwind_waiter_panic_payload_drop_panic_does_not_abort() {
    struct PanicOnDropPayload;

    impl Drop for PanicOnDropPayload {
        fn drop(&mut self) {
            std::panic::panic_any(PanicOnDropPayload);
        }
    }

    struct PanicPayloadWaiter(NotifyWaiters);

    impl Waiter for PanicPayloadWaiter {
        type Registration = <NotifyWaiters as Waiter>::Registration;

        fn register(&self) -> Self::Registration {
            Waiter::register(&self.0)
        }

        fn wake(&self) {
            std::panic::panic_any(PanicOnDropPayload);
        }
    }

    let arena = ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build_async_with(PanicPayloadWaiter(NotifyWaiters::new(1)))
        .unwrap();

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _buf = arena.allocate().unwrap();
        panic!("primary unwind with panicking waiter payload drop");
    }));
    let payload = res.expect_err("primary panic must survive panicking payload destructor");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"primary unwind with panicking waiter payload drop")
    );
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scaled_buddy_higher_order_waiter_wakes_after_transient_provider_failure() {
    let fail_ring1 = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let fail_cb = Arc::clone(&fail_ring1);
    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 && fail_cb.load(Ordering::SeqCst) {
            return Err(BuildError::OutOfMemory);
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    // Ring 0 is 4096B (max order 0); ring 1 is 8192B (max order 1).
    let geo = BuddyGeometry::exact(nz(4096), nz(4096)).unwrap();
    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(2))
            .expansion_coefficient(2.0)
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    // Hold a block on ring 0 so a lower-order free happens after recovery.
    let held0 = arena.allocate(nz(4096)).unwrap();

    // Waiter requests 8192B (order 1 > ring 0's max order 0); ring 1 fails
    // transiently so the waiter parks on order 1.
    let wait_arena = arena.clone();
    let waiter = tokio::spawn(async move { wait_arena.allocate_async(nz(8192)).await.unwrap() });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while arena.waiting().load(Ordering::SeqCst) < 1 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // Provider recovers; freeing `held0` on ring 0 must wake the parked
    // higher-order waiter so it retries expansion and succeeds.
    fail_ring1.store(false, Ordering::SeqCst);
    drop(held0);

    let buf = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("scaled higher-order buddy waiter stranded after provider recovery")
        .unwrap();
    assert_eq!(buf.capacity(), 8192);
    drop(buf);
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scaled_buddy_recovers_after_transient_failure_with_default_backoff() {
    let fail_ring1 = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let fail_cb = Arc::clone(&fail_ring1);
    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 && fail_cb.load(Ordering::SeqCst) {
            return Err(BuildError::OutOfMemory);
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    // Default `ElasticPolicy::new()` has `expand_backoff_ops = 256`.
    // Ring 0 is 1024B; ring 1 is 2048B.
    let geo = BuddyGeometry::exact(nz(1024), nz(512)).unwrap();
    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(2))
            .expansion_coefficient(2.0)
            .policy(ElasticPolicy::new().placement(PlacementPolicy::FirstFit))
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    // Hold one small block on ring 0 while a 2048B waiter hits a transient
    // provider failure and parks with `provision_backoff_remaining = 256`.
    let held0 = arena.allocate(nz(512)).unwrap();
    let wait_arena = arena.clone();
    let waiter = tokio::spawn(async move { wait_arena.allocate_async(nz(2048)).await.unwrap() });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while arena.waiting().load(Ordering::SeqCst) < 1 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // Provider recovers; dropping `held0` brings `bytes_live == 0` and wakes
    // the parked 2048B waiter, which must bypass FullAt backoff on an empty
    // arena and succeed immediately (not wait for 256 attempts).
    fail_ring1.store(false, Ordering::SeqCst);
    drop(held0);

    let buf = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("parked higher-order waiter stranded by default provision backoff")
        .unwrap();
    assert_eq!(buf.capacity(), 2048);
    drop(buf);
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn equal_sized_buddy_waiter_wakes_after_transient_provider_failure() {
    let fail_ring1 = Arc::new(std::sync::atomic::AtomicBool::new(true));
    let fail_cb = Arc::clone(&fail_ring1);
    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 && fail_cb.load(Ordering::SeqCst) {
            return Err(BuildError::OutOfMemory);
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    // Two equal-sized 1 KiB rings (`expansion_coefficient = 1.0`), 256B min block.
    let geo = BuddyGeometry::exact(nz(1024), nz(256)).unwrap();
    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(2))
            .policy(fast_policy())
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build_async()
    .unwrap();

    // Fragment ring 0 with two 256B blocks; a 1 KiB request fails ring 1
    // expansion transiently and parks on order 2.
    let pin_a = arena.allocate(nz(256)).unwrap();
    let pin_b = arena.allocate(nz(256)).unwrap();
    let wait_arena = arena.clone();
    let waiter = tokio::spawn(async move { wait_arena.allocate_async(nz(1024)).await.unwrap() });
    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while arena.waiting().load(Ordering::SeqCst) < 1 {
        assert!(tokio::time::Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }

    // Provider recovers; freeing one 256B block while the other stays pinned
    // must still wake the parked 1 KiB waiter so it expands ring 1 and succeeds.
    fail_ring1.store(false, Ordering::SeqCst);
    drop(pin_a);

    let buf = timeout(Duration::from_secs(2), waiter)
        .await
        .expect("equal-sized buddy waiter stranded after provider recovery")
        .unwrap();
    assert_eq!(buf.capacity(), 1024);
    drop((buf, pin_b));
    assert_eq!(arena.metrics().bytes_live, 0);
}
