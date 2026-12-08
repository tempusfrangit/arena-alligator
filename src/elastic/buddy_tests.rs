use core::alloc::Layout;
use core::num::NonZeroUsize;
use core::ptr::NonNull;

#[cfg(all(feature = "std", not(loom), not(miri)))]
use alloc::vec::Vec;
use bytes::BufMut;

use crate::sync::Arc;
use crate::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use crate::{
    AllocError, BuddyGeometry, BuildError, Dealloc, ElasticBuddyArena, ElasticPolicy, HeapDealloc,
    InitPolicy, PageSize, PlacementPolicy, RingRegion, RingSpec,
};

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn exact_geo(total: usize, min_block: usize) -> BuddyGeometry {
    BuddyGeometry::exact(nz(total), nz(min_block)).unwrap()
}

fn fast_policy() -> ElasticPolicy {
    ElasticPolicy::new()
        .expand_threshold_bps(8_000)
        .quiesce_threshold_bps(7_500)
        .expand_backoff_ops(0)
        .min_ring_hold_ops(0)
}

#[test]
fn basic_expand_split_coalesce_and_quiesce_drop() {
    let arena = ElasticBuddyArena::builder(exact_geo(4096, 512), nz(3))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    assert_eq!(arena.min_block_size(), 512);
    assert_eq!(arena.max_ring_size(), 4096);
    assert_eq!(arena.max_rings(), 3);
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().largest_free_block, 4096);

    // 2048 + 1024 = 3072 / 4096 = 75% < 80% -> stays on 1 ring.
    let mut b1 = arena.allocate(nz(2048)).unwrap();
    b1.put_slice(b"half");
    let mut b2 = arena.allocate(nz(1024)).unwrap();
    b2.put_slice(b"quarter");
    assert_eq!(arena.metrics().active_rings, 1);
    assert!(arena.metrics().splits > 0);
    assert_eq!(arena.metrics().bytes_live, 3072);
    assert_eq!(arena.metrics().largest_free_block, 1024);

    // +512 = 3584 / 4096 = 87.5% >= 80% -> preemptively expands ring 1!
    let b3 = arena.allocate(nz(512)).unwrap();
    let m = arena.metrics();
    assert_eq!(m.active_rings, 2);
    assert_eq!(m.active_capacity, 8192);
    assert_eq!(m.expansions, 1);
    assert_eq!(m.largest_free_block, 4096);

    // Allocate two 4096-byte blocks -> opens ring 2, then exhausts all 3 rings.
    let f1 = b1.freeze();
    let f2 = b2.freeze();
    let b4 = arena.allocate(nz(4096)).unwrap();
    let b5 = arena.allocate(nz(4096)).unwrap();
    assert_eq!(arena.metrics().active_rings, 3);
    assert_eq!(arena.allocate(nz(1024)).unwrap_err(), AllocError::ArenaFull);

    // Drop everything -> coalesces and drops rings 2 and 1 cleanly!
    drop((f1, f2, b3, b4, b5));
    let m = arena.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.drops, 2);
    assert_eq!(m.bytes_live, 0);
    assert_eq!(m.largest_free_block, 4096);
    assert!(m.coalesces > 0);
    assert_eq!(m.allocations_ok, m.frees);
}

#[test]
fn fragmentation_triggers_expansion_and_hold_window_prevents_thrash() {
    // 2048 total, 512 min block (4 order-0 blocks): 3 blocks = 75% < 80%
    // (never preemptively expands).
    let arena = ElasticBuddyArena::builder(exact_geo(2048, 512), nz(2))
        .policy(
            ElasticPolicy::new()
                .expand_threshold_bps(8_000)
                .quiesce_threshold_bps(7_500)
                .expand_backoff_ops(0)
                .min_ring_hold_ops(2)
                .placement(PlacementPolicy::FirstFit),
        )
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    // Allocate 3 x 512 = 1536/2048 = 75% (< 80%, stays at 1 ring!).
    // Blocks claimed are 0, 1, 2 (block 3 free). Drop block 1 -> blocks 0 & 2
    // remain live (1024/2048 = 50%), blocks 1 & 3 are non-buddies -> max free = 512!
    let b0 = arena.allocate(nz(512)).unwrap();
    let b1 = arena.allocate(nz(512)).unwrap();
    let b2 = arena.allocate(nz(512)).unwrap();
    assert_eq!(arena.metrics().active_rings, 1);
    drop(b1);
    assert_eq!(arena.metrics().bytes_live, 1024);
    assert_eq!(arena.metrics().largest_free_block, 512);

    // Request 1024 bytes -> ring 0 is fragmented (only 50% live, max free 512)
    // -> forces expansion onto ring 1!
    let big = arena.allocate(nz(1024)).unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    assert_eq!(arena.metrics().expansions, 1);

    // Dropping `big` is free #1 of `min_ring_hold_ops(2)` -> ring 1 stays open
    // instead of immediately unmapping!
    drop(big);
    assert_eq!(arena.metrics().active_rings, 2);
    assert_eq!(arena.metrics().drops, 0);

    // Another 1024-byte request reuses warm ring 1 with ZERO new expansion!
    let big2 = arena.allocate(nz(1024)).unwrap();
    assert_eq!(arena.metrics().expansions, 1);

    // Free #2 (`big2`) is still inside hold window; Free #3 (`b0`) quiesces & drops ring 1!
    drop(big2);
    assert_eq!(arena.metrics().active_rings, 2);
    drop(b0);
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().drops, 1);

    drop(b2);
}

#[test]
fn expansion_coefficient_scales_buddy_rings_and_satisfies_larger_requests() {
    // Base ring 0 = 4096, coeff = 2.0, max_rings = 3 -> rings: 4096, 8192, 16384.
    let arena = ElasticBuddyArena::builder(exact_geo(4096, 512), nz(3))
        .expansion_coefficient(2.0)
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    assert_eq!(arena.max_ring_size(), 16384);
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().active_capacity, 4096);

    // Exceeds largest ring (16384) -> fails fast without opening any rings!
    assert_eq!(
        arena.allocate(nz(16385)).unwrap_err(),
        AllocError::RequestTooLarge
    );
    assert_eq!(
        arena.allocate(NonZeroUsize::MAX).unwrap_err(),
        AllocError::RequestTooLarge
    );
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().expansions, 0);
    assert_eq!(arena.metrics().allocations_failed, 2);

    // Request 16384 while only ring 0 (4096) is open -> escalates through
    // ring 1 (8192) to ring 2 (16384) and succeeds!
    let mut huge = arena.allocate(nz(16384)).unwrap();
    assert_eq!(huge.capacity(), 16384);
    huge.put_bytes(0xAB, 16384);
    assert_eq!(arena.metrics().active_rings, 3);
    assert_eq!(arena.metrics().active_capacity, 4096 + 8192 + 16384);
    assert_eq!(arena.metrics().expansions, 2);

    drop(huge);
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().drops, 2);
}

#[test]
fn nearest_geometry_caps_visible_capacity_across_expanded_rings() {
    // 3000 snaps to 4096, 300 snaps to 512, cap_capacity = true.
    let geo = BuddyGeometry::nearest(nz(3000), nz(300)).unwrap();
    let arena = ElasticBuddyArena::builder(geo, nz(2))
        .expansion_coefficient(2.0)
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    // Request 5000 bytes -> expands to ring 1 (8192 bytes) and caps visible
    // capacity to 5000!
    let buf = arena.allocate(nz(5000)).unwrap();
    assert_eq!(buf.capacity(), 5000);
    assert_eq!(arena.metrics().bytes_live, 8192);
    drop(buf);
}

#[test]
fn frozen_bytes_pins_quiescing_buddy_ring_and_allows_o1_reopen() {
    let arena = ElasticBuddyArena::builder(exact_geo(4096, 512), nz(2))
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    let mut b0 = arena.allocate(nz(4096)).unwrap();
    b0.put_slice(b"ring0");
    let f0 = b0.freeze();
    assert_eq!(arena.metrics().active_rings, 2);

    let mut b1 = arena.allocate(nz(512)).unwrap();
    b1.put_slice(b"ring1-pin");
    let pin1 = b1.freeze();

    // Drop ring 0 -> total_live = 512 < 75% of 4096 -> ring 1 quiesces while pinned.
    drop(f0);
    let m = arena.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 1);
    assert_eq!(m.draining_capacity, 4096);
    assert_eq!(m.drops, 0);

    // Push live to 3584 (512 on quiescing ring 1 + 3072 on ring 0 = 87.5%) ->
    // re-opens ring 1 in O(1)!
    let burst1 = arena.allocate(nz(2048)).unwrap();
    let burst2 = arena.allocate(nz(1024)).unwrap();
    let m = arena.metrics();
    assert_eq!(m.active_rings, 2);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.reopens, 1);
    assert_eq!(m.expansions, 1);

    assert_eq!(&pin1[..], b"ring1-pin");
    drop((burst1, burst2, pin1));
    assert_eq!(arena.metrics().drops, 1);
}

#[test]
fn init_policy_zero_scrubs_dirty_buddy_memory_on_cold_alloc_and_before_dealloc() {
    struct ScrubVerifyDealloc {
        layout: Layout,
        all_zero: Arc<AtomicBool>,
        deallocs: Arc<AtomicUsize>,
    }

    unsafe impl Dealloc for ScrubVerifyDealloc {
        unsafe fn dealloc(self, ptr: *mut u8, len: usize) {
            let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
            if !slice.iter().all(|&b| b == 0) {
                self.all_zero.store(false, Ordering::SeqCst);
            }
            self.deallocs.fetch_add(1, Ordering::SeqCst);
            unsafe { alloc::alloc::dealloc(ptr, self.layout) };
        }
    }

    let all_zero = Arc::new(AtomicBool::new(true));
    let deallocs = Arc::new(AtomicUsize::new(0));
    let z = Arc::clone(&all_zero);
    let d = Arc::clone(&deallocs);

    // Provider fills memory with 0xDE, and we allocate the whole ring so both
    // cold-zeroing and return-scrubbing cover every byte before `Dealloc`.
    let arena = unsafe {
        ElasticBuddyArena::builder(exact_geo(2048, 512), nz(2))
            .init_policy(InitPolicy::Zero)
            .policy(fast_policy().placement(PlacementPolicy::FirstFit))
            .with_provider(
                move |spec: RingSpec| -> Result<RingRegion<ScrubVerifyDealloc>, ()> {
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    let ptr = alloc::alloc::alloc(layout);
                    let nn = NonNull::new(ptr).ok_or(())?;
                    core::ptr::write_bytes(ptr, 0xDE, spec.total_size);
                    Ok(RingRegion {
                        ptr: nn,
                        len: spec.total_size,
                        dealloc: ScrubVerifyDealloc {
                            layout,
                            all_zero: Arc::clone(&z),
                            deallocs: Arc::clone(&d),
                        },
                        meta: (),
                    })
                },
            )
            .build()
            .unwrap()
    };

    let mut b0 = arena.allocate(nz(2048)).unwrap();
    let chunk0 = b0.chunk_mut();
    // SAFETY: `InitPolicy::Zero` initialized all 2048 bytes to 0.
    let raw0 = unsafe { core::slice::from_raw_parts(chunk0.as_mut_ptr(), chunk0.len()) };
    assert!(raw0.iter().all(|&b| b == 0));
    b0.put_bytes(0xAA, 2048);

    let mut b1 = arena.allocate(nz(2048)).unwrap();
    let chunk1 = b1.chunk_mut();
    let raw1 = unsafe { core::slice::from_raw_parts(chunk1.as_mut_ptr(), chunk1.len()) };
    assert!(raw1.iter().all(|&b| b == 0));
    b1.put_bytes(0xBB, 2048);

    // Drop ring 0 & ring 1 allocations -> ring 1 drops and verifies all 0x00!
    drop((b0, b1));
    assert_eq!(deallocs.load(Ordering::SeqCst), 1);
    assert!(all_zero.load(Ordering::SeqCst));

    drop(arena);
    assert_eq!(deallocs.load(Ordering::SeqCst), 2);
    assert!(all_zero.load(Ordering::SeqCst));
}

#[test]
fn auto_spill_on_expansion_buddy_ring_drops_quiescing_ring_immediately() {
    #[derive(Debug, PartialEq, Eq)]
    struct BuddyMeta(u32);

    let arena = unsafe {
        ElasticBuddyArena::builder(exact_geo(1024, 256), nz(2))
            .auto_spill()
            .init_policy(InitPolicy::Zero)
            .policy(fast_policy().placement(PlacementPolicy::FirstFit))
            .with_provider(
                |spec: RingSpec| -> Result<RingRegion<HeapDealloc, BuddyMeta>, ()> {
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    let ptr = NonNull::new(alloc::alloc::alloc(layout)).ok_or(())?;
                    Ok(RingRegion {
                        ptr,
                        len: spec.total_size,
                        dealloc: HeapDealloc::new(layout),
                        meta: BuddyMeta(spec.ring_index as u32),
                    })
                },
            )
            .build()
            .unwrap()
    };

    let b0 = arena.allocate(nz(1024)).unwrap();
    assert_eq!(b0.ring_meta::<BuddyMeta>(), Some(&BuddyMeta(0)));
    let mut b1 = arena.allocate(nz(256)).unwrap();
    assert_eq!(b1.ring_meta::<BuddyMeta>(), Some(&BuddyMeta(1)));
    b1.put_bytes(0x77, 256);

    // Drop ring 0 -> ring 1 enters Quiescing while pinned by `b1`.
    drop(b0);
    assert_eq!(arena.metrics().quiescing_rings, 1);
    assert_eq!(arena.metrics().drops, 0);

    // Overflow `b1` -> spills to heap, immediately releases ring 1 (`drops == 1`)
    // and clears `ring_meta()`!
    b1.put_u8(0x88);
    assert!(b1.is_spilled());
    assert_eq!(b1.ring_meta::<BuddyMeta>(), None);
    let m = arena.metrics();
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.drops, 1);
    assert_eq!(m.spills, 1);
    assert_eq!(m.bytes_live, 0);

    let bytes = b1.freeze();
    assert_eq!(bytes.len(), 257);
    assert_eq!(bytes[256], 0x88);
}

#[test]
fn invalid_provider_region_runs_dealloc_and_panicking_provider_unwinds_cleanly() {
    struct TrackedDealloc {
        layout: Layout,
        original_ptr: *mut u8,
        deallocs: Arc<AtomicUsize>,
    }

    unsafe impl Send for TrackedDealloc {}
    unsafe impl Sync for TrackedDealloc {}

    unsafe impl Dealloc for TrackedDealloc {
        unsafe fn dealloc(self, _ptr: *mut u8, _len: usize) {
            self.deallocs.fetch_add(1, Ordering::SeqCst);
            unsafe { alloc::alloc::dealloc(self.original_ptr, self.layout) };
        }
    }

    // Misaligned region on ring 0 build -> `InvalidAlignment`, dealloc runs (zero leak under Miri).
    let deallocs = Arc::new(AtomicUsize::new(0));
    let d1 = Arc::clone(&deallocs);
    let geo = exact_geo(1024, 256).with_alignment(nz(64)).unwrap();
    let err = unsafe {
        ElasticBuddyArena::builder(geo, nz(2))
            .with_provider(
                move |spec: RingSpec| -> Result<RingRegion<TrackedDealloc>, ()> {
                    let layout = Layout::from_size_align(spec.total_size + 64, 64).unwrap();
                    let base = alloc::alloc::alloc(layout);
                    let misaligned = NonNull::new(base.add(1)).ok_or(())?;
                    Ok(RingRegion {
                        ptr: misaligned,
                        len: spec.total_size,
                        dealloc: TrackedDealloc {
                            layout,
                            original_ptr: base,
                            deallocs: Arc::clone(&d1),
                        },
                        meta: (),
                    })
                },
            )
            .build()
            .unwrap_err()
    };
    assert_eq!(err, BuildError::InvalidAlignment);
    assert_eq!(deallocs.load(Ordering::SeqCst), 1);

    // Undersized region on ring 1 -> dealloc runs cleanly!
    let deallocs2 = Arc::new(AtomicUsize::new(0));
    let d2 = Arc::clone(&deallocs2);
    let arena = unsafe {
        ElasticBuddyArena::builder(exact_geo(1024, 512), nz(2))
            .policy(fast_policy())
            .with_provider(
                move |spec: RingSpec| -> Result<RingRegion<TrackedDealloc>, ()> {
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    let base = alloc::alloc::alloc(layout);
                    let ptr = NonNull::new(base).ok_or(())?;
                    let len = if spec.ring_index == 1 {
                        spec.total_size - 1
                    } else {
                        spec.total_size
                    };
                    Ok(RingRegion {
                        ptr,
                        len,
                        dealloc: TrackedDealloc {
                            layout,
                            original_ptr: base,
                            deallocs: Arc::clone(&d2),
                        },
                        meta: (),
                    })
                },
            )
            .build()
            .unwrap()
    };

    let b0 = arena.allocate(nz(1024)).unwrap();
    assert_eq!(deallocs2.load(Ordering::SeqCst), 1);
    assert_eq!(arena.allocate(nz(512)).unwrap_err(), AllocError::ArenaFull);
    assert_eq!(deallocs2.load(Ordering::SeqCst), 2);
    drop(b0);
    drop(arena);
    assert_eq!(deallocs2.load(Ordering::SeqCst), 3);
}

#[cfg(feature = "std")]
#[test]
fn panicking_buddy_provider_during_preemptive_expand_releases_block() {
    let should_panic = Arc::new(AtomicBool::new(true));
    let flag = Arc::clone(&should_panic);

    let arena = unsafe {
        ElasticBuddyArena::builder(exact_geo(1024, 512), nz(2))
            .policy(fast_policy())
            .with_provider(
                move |spec: RingSpec| -> Result<RingRegion<HeapDealloc>, ()> {
                    if spec.ring_index == 1 && flag.load(Ordering::Relaxed) {
                        panic!("buddy provider boom");
                    }
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    let ptr = NonNull::new(alloc::alloc::alloc(layout)).ok_or(())?;
                    Ok(RingRegion {
                        ptr,
                        len: spec.total_size,
                        dealloc: HeapDealloc::new(layout),
                        meta: (),
                    })
                },
            )
            .build()
            .unwrap()
    };

    let b0 = arena.allocate(nz(512)).unwrap();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| arena.allocate(nz(512))));
    assert!(res.is_err());

    let m = arena.metrics();
    assert_eq!(m.bytes_live, 512);
    assert_eq!(m.allocations_ok, 2);
    assert_eq!(m.frees, 1);

    should_panic.store(false, Ordering::Relaxed);
    let b1 = arena.allocate(nz(512)).unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    drop((b0, b1));
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[cfg(feature = "hazmat-raw-access")]
#[test]
fn hazmat_raw_elastic_buddy_arena_exposes_ring_meta_and_freezes() {
    #[derive(Debug, PartialEq, Eq)]
    struct RdmaKey(u32);

    let arena = unsafe {
        ElasticBuddyArena::builder(exact_geo(1024, 256), nz(2))
            .hazmat_raw_access()
            .policy(fast_policy().placement(PlacementPolicy::FirstFit))
            .with_provider(
                |spec: RingSpec| -> Result<RingRegion<HeapDealloc, RdmaKey>, ()> {
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    let ptr = NonNull::new(alloc::alloc::alloc(layout)).ok_or(())?;
                    Ok(RingRegion {
                        ptr,
                        len: spec.total_size,
                        dealloc: HeapDealloc::new(layout),
                        meta: RdmaKey(0x2000 + spec.ring_index as u32),
                    })
                },
            )
            .build()
            .unwrap()
    };

    let r0 = arena.raw_alloc(nz(1024)).unwrap();
    assert_eq!(r0.ring_meta::<RdmaKey>(), Some(&RdmaKey(0x2000)));
    let mut r1 = arena.raw_alloc(nz(512)).unwrap();
    assert_eq!(r1.ring_meta::<RdmaKey>(), Some(&RdmaKey(0x2001)));

    // SAFETY: writing within `r1`'s 512-byte region before freezing 0..5.
    let bytes = unsafe {
        core::ptr::copy_nonoverlapping(b"buddy".as_ptr(), r1.as_mut_ptr(), 5);
        r1.freeze(0..5).unwrap()
    };
    assert_eq!(&bytes[..], b"buddy");

    drop((r0, bytes));
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().drops, 1);
}

#[test]
fn overflow_max_rings_and_invalid_coeff_rejected() {
    let geo = exact_geo(4096, 512);
    assert_eq!(
        ElasticBuddyArena::builder(geo, NonZeroUsize::MAX)
            .page_size(PageSize::Unknown)
            .build()
            .unwrap_err(),
        BuildError::SizeOverflow
    );

    for bad in [0.5, 0.0, -2.0, f64::NAN, f64::INFINITY] {
        assert_eq!(
            ElasticBuddyArena::builder(geo, nz(2))
                .expansion_coefficient(bad)
                .page_size(PageSize::Unknown)
                .build()
                .unwrap_err(),
            BuildError::InvalidElasticPolicy
        );
    }
}

#[test]
fn dropping_buddy_arena_with_live_buffers_and_frozen_bytes() {
    let arena = ElasticBuddyArena::builder(exact_geo(1024, 256), nz(2))
        .init_policy(InitPolicy::Zero)
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    let mut b0 = arena.allocate(nz(1024)).unwrap();
    b0.put_slice(b"ring0-data");
    let f0 = b0.freeze();
    let mut b1 = arena.allocate(nz(512)).unwrap();
    b1.put_slice(b"ring1-data");

    drop(arena);
    assert_eq!(&f0[..], b"ring0-data");
    drop((f0, b1));
}

#[cfg(all(feature = "std", not(loom), not(miri)))]
#[test]
fn concurrent_elastic_buddy_arena_stress() {
    let arena = ElasticBuddyArena::builder(exact_geo(8192, 256), nz(4))
        .policy(
            ElasticPolicy::new()
                .expand_threshold_bps(7_500)
                .quiesce_threshold_bps(6_000)
                .expand_backoff_ops(4)
                .min_ring_hold_ops(4),
        )
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    let mut threads = Vec::new();
    for tid in 0..4u8 {
        let arena = arena.clone();
        threads.push(std::thread::spawn(move || {
            let mut held = Vec::new();
            let sizes = [256usize, 512, 1024, 2048];
            for step in 0..150 {
                let sz = sizes[step % sizes.len()];
                if let Ok(mut buf) = arena.allocate(nz(sz)) {
                    buf.put_bytes(tid, sz.min(128));
                    held.push(buf.freeze());
                }
                if step % 5 == 0 {
                    for b in held.drain(..) {
                        assert!(b.iter().all(|&x| x == tid));
                    }
                }
            }
            held.clear();
        }));
    }

    for t in threads {
        t.join().unwrap();
    }

    let m = arena.metrics();
    assert_eq!(m.bytes_live, 0);
    assert_eq!(m.allocations_ok, m.frees);
}

#[test]
fn expansion_coefficient_size_overflow_fails_fast_without_huge_allocation() {
    let geo = exact_geo(512, 512);

    // Every ring at least doubles when coeff > 1.0, so 64 rings overflows usize
    // on 64-bit (and 32-bit).
    let err = ElasticBuddyArena::builder(geo, nz(64))
        .expansion_coefficient(2.0)
        .page_size(PageSize::Unknown)
        .build()
        .unwrap_err();
    assert!(matches!(err, BuildError::SizeOverflow));

    // Even a huge `max_rings` whose `max_rings * base_total` fits in `usize`
    // must fail fast with `SizeOverflow` rather than trying to reserve GBs and
    // failing with `OutOfMemory`.
    let err = ElasticBuddyArena::builder(geo, nz(100_000_000))
        .expansion_coefficient(2.0)
        .page_size(PageSize::Unknown)
        .build()
        .unwrap_err();
    assert!(matches!(err, BuildError::SizeOverflow));
}

#[test]
fn init_policy_zero_partial_split_coalesce_and_warm_cold_reuse() {
    let ring1_scrubbed = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&ring1_scrubbed);

    struct InspectDealloc {
        ring_idx: usize,
        layout: Layout,
        flag: Arc<AtomicBool>,
    }

    unsafe impl Dealloc for InspectDealloc {
        unsafe fn dealloc(self, ptr: *mut u8, len: usize) {
            if self.ring_idx == 1 {
                let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
                assert!(
                    slice.iter().all(|&b| b == 0),
                    "ring 1 must be scrubbed before dealloc"
                );
                self.flag.store(true, Ordering::SeqCst);
            }
            unsafe { alloc::alloc::dealloc(ptr, self.layout) };
        }
    }

    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let raw = unsafe { alloc::alloc::alloc(layout) };
        let ptr = NonNull::new(raw).ok_or(BuildError::OutOfMemory)?;
        // Poison backing memory with non-zero bytes so cold zeroing is observable.
        unsafe { core::ptr::write_bytes(ptr.as_ptr(), 0xCC, spec.total_size) };
        Ok(RingRegion {
            ptr,
            len: spec.total_size,
            dealloc: InspectDealloc {
                ring_idx: spec.ring_index,
                layout,
                flag: Arc::clone(&flag),
            },
            meta: (),
        })
    };

    let arena = unsafe {
        ElasticBuddyArena::builder(exact_geo(2048, 512), nz(2))
            .policy(fast_policy().placement(PlacementPolicy::FirstFit))
            .init_policy(InitPolicy::Zero)
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build()
    .unwrap();

    // 1. Allocate a 512B sub-block from cold 2048B ring 0 (splits 2048 -> 1024 -> 512).
    let mut sub = arena.allocate(nz(512)).unwrap();
    {
        let chunk = sub.chunk_mut();
        let sub_slice = unsafe { core::slice::from_raw_parts(chunk.as_mut_ptr(), chunk.len()) };
        assert!(sub_slice.iter().all(|&b| b == 0));
    }
    sub.put_bytes(0x5A, 512);
    drop(sub);

    // 2. Re-allocate 512B (warm path: order-0 block 0 was scrubbed and marked zeroed).
    let mut warm = arena.allocate(nz(512)).unwrap();
    {
        let chunk = warm.chunk_mut();
        let warm_slice = unsafe { core::slice::from_raw_parts(chunk.as_mut_ptr(), chunk.len()) };
        assert!(warm_slice.iter().all(|&b| b == 0));
    }
    warm.put_bytes(0x77, 512);
    drop(warm);

    // 3. Allocate full 2048B on ring 0: sub-block [0..512] is marked zeroed,
    //    but [512..2048] is STILL cold 0xCC; `zero_if_cold` MUST detect that
    //    the full range is not zeroed and clear all 2048 bytes!
    let mut full = arena.allocate(nz(2048)).unwrap();
    {
        let chunk = full.chunk_mut();
        let full_slice = unsafe { core::slice::from_raw_parts(chunk.as_mut_ptr(), chunk.len()) };
        assert!(full_slice.iter().all(|&b| b == 0));
    }
    full.put_bytes(0x99, 2048);

    // Ring 0 is full -> ring 1 expanded. Allocate a 512B sub-block on ring 1,
    // dirty it, then drop both so ring 1 scrubs and drops cleanly.
    let mut r1_sub = arena.allocate(nz(512)).unwrap();
    {
        let chunk = r1_sub.chunk_mut();
        let r1_slice = unsafe { core::slice::from_raw_parts(chunk.as_mut_ptr(), chunk.len()) };
        assert!(r1_slice.iter().all(|&b| b == 0));
    }
    r1_sub.put_bytes(0xAB, 512);

    // Fill remaining 1536B on ring 1 so its backing isn't left uninitialized
    // 0xCC when `InspectDealloc` checks the whole ring on drop!
    let mut r1_b = arena.allocate(nz(512)).unwrap();
    r1_b.put_bytes(0xCD, 512);
    let mut r1_c = arena.allocate(nz(1024)).unwrap();
    r1_c.put_bytes(0xEF, 1024);

    drop((full, r1_sub, r1_b, r1_c));
    assert!(ring1_scrubbed.load(Ordering::SeqCst));
    assert_eq!(arena.metrics().drops, 1);
}

#[test]
fn empty_freeze_releases_block_and_quiescing_ring_immediately() {
    let arena = ElasticBuddyArena::builder(exact_geo(1024, 512), nz(2))
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .init_policy(InitPolicy::Zero)
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    let b0 = arena.allocate(nz(1024)).unwrap();
    let b1 = arena.allocate(nz(512)).unwrap();
    // Drop b0 so ring 1 transitions to Quiescing while b1 is live.
    drop(b0);
    assert_eq!(arena.metrics().quiescing_rings, 1);

    // Freezing an empty buffer must release the block immediately, dropping
    // the quiescing ring even while the returned empty `Bytes` is still held.
    let empty = b1.freeze();
    assert!(empty.is_empty());

    let m = arena.metrics();
    assert_eq!(m.bytes_live, 0);
    assert_eq!(m.frozen, 1);
    assert_eq!(m.frees, 2);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.drops, 1);
    drop(empty);
}

#[test]
fn ring_spec_alignment_and_ring_meta_edge_cases() {
    struct RecordedSpec {
        seen: AtomicBool,
        total_size: AtomicUsize,
        slot_capacity: AtomicUsize,
        slot_count: AtomicUsize,
        alignment: AtomicUsize,
    }
    impl RecordedSpec {
        fn new() -> Self {
            Self {
                seen: AtomicBool::new(false),
                total_size: AtomicUsize::new(0),
                slot_capacity: AtomicUsize::new(0),
                slot_count: AtomicUsize::new(0),
                alignment: AtomicUsize::new(0),
            }
        }
        fn record(&self, spec: RingSpec) {
            self.total_size.store(spec.total_size, Ordering::SeqCst);
            self.slot_capacity
                .store(spec.slot_capacity, Ordering::SeqCst);
            self.slot_count.store(spec.slot_count, Ordering::SeqCst);
            self.alignment.store(spec.alignment, Ordering::SeqCst);
            self.seen.store(true, Ordering::SeqCst);
        }
    }

    let specs = Arc::new([
        RecordedSpec::new(),
        RecordedSpec::new(),
        RecordedSpec::new(),
    ]);
    let specs_cb = Arc::clone(&specs);

    // Explicit alignment (1024 == min_block_size), scaling coeff = 2.0.
    let geo = exact_geo(4096, 1024).with_alignment(nz(1024)).unwrap();
    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        specs_cb[spec.ring_index].record(spec);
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
    let arena = unsafe {
        ElasticBuddyArena::builder(geo, nz(3))
            .expansion_coefficient(2.0)
            .policy(fast_policy().placement(PlacementPolicy::FirstFit))
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build()
    .unwrap();

    // Base ring 0: 4096 total, 4 x 1024B slots, align 1024.
    let mut b0 = arena.allocate(nz(4096)).unwrap();
    assert_eq!((b0.chunk_mut().as_mut_ptr() as usize) % 1024, 0);
    assert_eq!(b0.ring_meta::<u64>(), Some(&0u64));
    assert_eq!(b0.ring_meta::<()>(), None);

    // Ring 1 (8192 total, align 1024):
    let mut b1 = arena.allocate(nz(8192)).unwrap();
    assert_eq!((b1.chunk_mut().as_mut_ptr() as usize) % 1024, 0);
    assert_eq!(b1.ring_meta::<u64>(), Some(&1u64));
    // Wrong metadata type returns `None`.
    assert_eq!(b1.ring_meta::<u32>(), None);
    assert_eq!(b1.ring_meta::<()>(), None);

    assert!(specs[0].seen.load(Ordering::SeqCst));
    assert_eq!(specs[0].total_size.load(Ordering::SeqCst), 4096);
    assert_eq!(specs[0].slot_capacity.load(Ordering::SeqCst), 1024);
    assert_eq!(specs[0].slot_count.load(Ordering::SeqCst), 4);
    assert_eq!(specs[0].alignment.load(Ordering::SeqCst), 1024);

    assert!(specs[1].seen.load(Ordering::SeqCst));
    assert_eq!(specs[1].total_size.load(Ordering::SeqCst), 8192);
    assert_eq!(specs[1].slot_capacity.load(Ordering::SeqCst), 1024);
    assert_eq!(specs[1].slot_count.load(Ordering::SeqCst), 8);
    assert_eq!(specs[1].alignment.load(Ordering::SeqCst), 1024);

    drop((b0, b1));

    // Provider returning default `()` metadata -> `ring_meta::<()>()` returns `None`.
    let unit_provider = |spec: RingSpec| -> Result<_, BuildError> {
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
    let unit_meta_arena = unsafe {
        ElasticBuddyArena::builder(exact_geo(1024, 512), nz(2))
            .page_size(PageSize::Unknown)
            .with_provider(unit_provider)
    }
    .build()
    .unwrap();
    let ub = unit_meta_arena.allocate(nz(512)).unwrap();
    assert_eq!(ub.ring_meta::<()>(), None);
    assert_eq!(ub.ring_meta::<u64>(), None);
    drop(ub);

    // Default heap-backed arena returns `None` for any `ring_meta`.
    let heap_arena = ElasticBuddyArena::builder(exact_geo(1024, 512), nz(2))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();
    let hb = heap_arena.allocate(nz(512)).unwrap();
    assert_eq!(hb.ring_meta::<u64>(), None);
    assert_eq!(hb.ring_meta::<()>(), None);
}

#[test]
fn provider_build_error_surfaces_as_provider_failed() {
    let err = unsafe {
        ElasticBuddyArena::builder(exact_geo(1024, 512), nz(2))
            .page_size(PageSize::Unknown)
            .with_provider(|_spec: RingSpec| {
                Err::<RingRegion<HeapDealloc>, _>(BuildError::OutOfMemory)
            })
    }
    .build()
    .unwrap_err();
    assert!(matches!(err, BuildError::ProviderFailed));
}

#[cfg(feature = "std")]
#[test]
fn provider_panic_during_on_demand_full_at_expansion_reverts_slot() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_cb = Arc::clone(&attempts);
    let provider = move |spec: RingSpec| -> Result<_, BuildError> {
        let n = attempts_cb.fetch_add(1, Ordering::SeqCst);
        if spec.ring_index == 1 && n == 1 {
            panic!("simulated on-demand FullAt provider panic");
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
        ElasticBuddyArena::builder(exact_geo(2048, 512), nz(2))
            .policy(
                ElasticPolicy::new()
                    .expand_threshold_bps(8_000)
                    .quiesce_threshold_bps(7_500)
                    .expand_backoff_ops(0)
                    .min_ring_hold_ops(0)
                    .placement(PlacementPolicy::FirstFit),
            )
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .build()
    .unwrap();

    let b0 = arena.allocate(nz(512)).unwrap();
    let b1 = arena.allocate(nz(512)).unwrap();
    let b2 = arena.allocate(nz(512)).unwrap();
    drop(b1); // Ring 0 at 50%, fragmented (max free = 512), ring 1 still Empty!
    assert_eq!(arena.metrics().active_rings, 1);

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = arena.allocate(nz(1024));
    }));
    assert!(panicked.is_err());
    // Slot 1 must have reverted from `Provisioning -> Empty`, so retrying works!
    assert_eq!(arena.metrics().active_rings, 1);

    let big = arena.allocate(nz(1024)).unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    drop((b0, b2, big));
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[test]
fn policy_edge_cases_single_ring_no_quiesce_and_backoff_burst() {
    // 1. `max_rings == 1`: behaves as a single-ring buddy arena without panic.
    let single = ElasticBuddyArena::builder(exact_geo(1024, 512), nz(1))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();
    let a = single.allocate(nz(512)).unwrap();
    let b = single.allocate(nz(512)).unwrap();
    assert!(matches!(
        single.allocate(nz(512)),
        Err(AllocError::ArenaFull)
    ));
    drop((a, b));
    assert_eq!(single.metrics().active_rings, 1);
    assert_eq!(single.metrics().expansions, 0);

    // 2. `quiesce_threshold_bps(0)`: disables automatic contraction (grow-only),
    //    so expanded rings remain `Allocating` even at 0 live bytes.
    let sticky = ElasticBuddyArena::builder(exact_geo(1024, 512), nz(2))
        .policy(
            ElasticPolicy::new()
                .expand_threshold_bps(8_000)
                .quiesce_threshold_bps(0)
                .expand_backoff_ops(0)
                .min_ring_hold_ops(0)
                .placement(PlacementPolicy::FirstFit),
        )
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();
    let s0 = sticky.allocate(nz(1024)).unwrap(); // expands ring 1
    let s1 = sticky.allocate(nz(512)).unwrap();
    drop((s0, s1));
    assert_eq!(sticky.metrics().active_rings, 2);
    assert_eq!(sticky.metrics().quiescing_rings, 0);
    assert_eq!(sticky.metrics().drops, 0);

    // 3. `expand_backoff_ops` suppresses preemptive expand below `burst_override_bps`,
    //    but `burst_override_bps` overrides backoff immediately.
    let backoff = ElasticBuddyArena::builder(exact_geo(2048, 256), nz(2))
        .policy(
            ElasticPolicy::new()
                .expand_threshold_bps(7_500)
                .quiesce_threshold_bps(5_000)
                .burst_override_bps(9_000)
                .expand_backoff_ops(100)
                .min_ring_hold_ops(0)
                .placement(PlacementPolicy::FirstFit),
        )
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    // First cycle: cross 75% (1536/2048) -> expand, then drop -> quiesce (arms backoff!).
    let f = backoff.allocate(nz(2048)).unwrap();
    assert_eq!(backoff.metrics().active_rings, 2);
    drop(f);
    assert_eq!(backoff.metrics().active_rings, 1);

    // During backoff: cross 75% (1536/2048 = 75%) -> suppressed (< 90% burst)!
    let p0 = backoff.allocate(nz(1024)).unwrap();
    let p1 = backoff.allocate(nz(512)).unwrap();
    assert_eq!(backoff.metrics().active_rings, 1);

    // Add 512B -> 2048/2048 = 100% >= 90% burst override -> expands immediately!
    let p2 = backoff.allocate(nz(512)).unwrap();
    assert_eq!(backoff.metrics().active_rings, 2);
    drop((p0, p1, p2));
}

#[cfg(feature = "hazmat-raw-access")]
#[test]
fn raw_elastic_buddy_arena_edge_cases() {
    // 1. `InitPolicy::Zero` + `BuddyGeometry::nearest` capped capacity +
    //    `expansion_coefficient > 1.0` + `RequestTooLarge` + `ArenaFull` +
    //    empty `freeze(0..0)` + `RawFreezeError` + quiesce/reopen.
    let geo = BuddyGeometry::nearest(nz(1024), nz(512)).unwrap();
    let arena = ElasticBuddyArena::builder(geo, nz(2))
        .expansion_coefficient(2.0) // ring 0: 1024, ring 1: 2048
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .init_policy(InitPolicy::Zero)
        .page_size(PageSize::Unknown)
        .hazmat_raw_access()
        .build()
        .unwrap();

    // Oversized request fails with `RequestTooLarge`.
    assert!(matches!(
        arena.raw_alloc(nz(4096)),
        Err(AllocError::RequestTooLarge)
    ));

    // Capped capacity on `BuddyGeometry::nearest`.
    let r0 = arena.raw_alloc(nz(600)).unwrap();
    assert_eq!(r0.capacity(), 600);
    // Ring 0 is full (1024/1024) -> ring 1 (2048B) preemptively expanded.
    assert_eq!(arena.metrics().active_rings, 2);

    // Verify `InitPolicy::Zero` cleared the backing memory.
    let r0_bytes = unsafe { core::slice::from_raw_parts(r0.as_ptr(), r0.capacity()) };
    assert!(r0_bytes.iter().all(|&b| b == 0));

    // Out-of-bounds freeze returns `RawFreezeError` and releases the block.
    let err = unsafe { r0.freeze(0..601) }.unwrap_err();
    assert_eq!(err.range(), 0..601);
    assert_eq!(err.capacity(), 600);
    assert_eq!(arena.metrics().bytes_live, 0);
    assert_eq!(arena.metrics().drops, 1);

    // Re-allocate ring 0 (`600` capped -> expands ring 1) and fill ring 1 to test `ArenaFull`.
    let r0 = arena.raw_alloc(nz(600)).unwrap();
    let r1_full = arena.raw_alloc(nz(2048)).unwrap();
    assert!(matches!(
        arena.raw_alloc(nz(512)),
        Err(AllocError::ArenaFull)
    ));
    drop(r1_full);

    // Hold a 512B block on ring 1 so after freeing `r0` via empty freeze,
    // `total_live (512) / lower_cap (1024) = 50% < 75%` -> ring 1 transitions to `Quiescing`!
    let r1_pin = arena.raw_alloc(nz(512)).unwrap();
    let empty = unsafe { r0.freeze(0..0) }.unwrap();
    assert!(empty.is_empty());
    assert_eq!(arena.metrics().frozen, 1);
    assert_eq!(arena.metrics().quiescing_rings, 1);

    // Reopen path: fill ring 0 again (1024/1024 = 100% >= 80%) -> reopens ring 1 in O(1)!
    let r0_again = arena.raw_alloc(nz(1024)).unwrap();
    assert_eq!(arena.metrics().reopens, 1);
    assert_eq!(arena.metrics().active_rings, 2);

    // Un-frozen `RawRegion::drop` releases cleanly.
    drop((r0_again, r1_pin, empty));
    let m = arena.metrics();
    assert_eq!(m.bytes_live, 0);
    assert_eq!(m.allocations_ok, m.frees);
    assert_eq!(m.drops, 2);
}

#[cfg(all(feature = "hazmat-raw-access", feature = "std"))]
#[test]
fn raw_elastic_buddy_provider_panic_does_not_leak_block() {
    // Provider panic during `raw_alloc` preemptive expansion must NOT leak
    // the already-claimed block (`RawRegion` constructed before expand).
    let provider = |spec: RingSpec| -> Result<_, BuildError> {
        if spec.ring_index == 1 {
            panic!("raw_alloc preemptive expand panic");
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
    let panic_on_ring1 = unsafe {
        ElasticBuddyArena::builder(exact_geo(1024, 512), nz(2))
            .policy(fast_policy().placement(PlacementPolicy::FirstFit))
            .page_size(PageSize::Unknown)
            .with_provider(provider)
    }
    .hazmat_raw_access()
    .build()
    .unwrap();

    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = panic_on_ring1.raw_alloc(nz(1024));
    }));
    assert!(res.is_err());
    assert_eq!(panic_on_ring1.metrics().bytes_live, 0);
    assert_eq!(panic_on_ring1.metrics().largest_free_block, 1024);
}

#[test]
fn init_policy_zero_cold_uninitialized_buddy_rings() {
    // Default heap-backed ElasticBuddyArena uses `alloc::alloc::alloc`
    // (uninitialized under Miri). Cold zeroing on base and expanded rings
    // (including split blocks) must be valid without creating `&mut [u8]` over
    // uninitialized bytes.
    let arena = ElasticBuddyArena::builder(exact_geo(1024, 512), nz(2))
        .init_policy(InitPolicy::Zero)
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    let mut b0 = arena.allocate(nz(1024)).unwrap();
    let mut b1 = arena.allocate(nz(512)).unwrap();
    for buf in [&mut b0, &mut b1] {
        let chunk = buf.chunk_mut();
        // SAFETY: `InitPolicy::Zero` cold-zeroed the entire block.
        let bytes = unsafe { core::slice::from_raw_parts(chunk.as_mut_ptr(), chunk.len()) };
        assert!(bytes.iter().all(|&b| b == 0));
    }
    drop((b0, b1));
}

#[test]
fn buddy_ring_meta_drops_before_dealloc() {
    let events = Arc::new(core::sync::atomic::AtomicUsize::new(0));
    struct OrderMeta(Arc<core::sync::atomic::AtomicUsize>);
    impl Drop for OrderMeta {
        fn drop(&mut self) {
            assert_eq!(self.0.swap(1, Ordering::SeqCst), 0);
        }
    }
    struct OrderDealloc {
        layout: Layout,
        events: Arc<core::sync::atomic::AtomicUsize>,
    }
    unsafe impl crate::Dealloc for OrderDealloc {
        unsafe fn dealloc(self, ptr: *mut u8, _len: usize) {
            assert_eq!(self.events.swap(2, Ordering::SeqCst), 1);
            unsafe { alloc::alloc::dealloc(ptr, self.layout) };
        }
    }

    let ev = Arc::clone(&events);
    let provider = move |spec: RingSpec| -> Result<RingRegion<OrderDealloc, OrderMeta>, ()> {
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let ptr = unsafe { alloc::alloc::alloc(layout) };
        let nn = NonNull::new(ptr).ok_or(())?;
        Ok(RingRegion {
            ptr: nn,
            len: spec.total_size,
            dealloc: OrderDealloc {
                layout,
                events: Arc::clone(&ev),
            },
            meta: OrderMeta(Arc::clone(&ev)),
        })
    };

    let arena = unsafe {
        ElasticBuddyArena::builder(exact_geo(4096, 512), nz(1))
            .page_size(PageSize::Unknown)
            .with_provider(provider)
            .build()
            .unwrap()
    };
    drop(arena);
    assert_eq!(events.load(Ordering::SeqCst), 2);
}

#[cfg(all(feature = "std", not(miri), not(loom)))]
#[test]
fn concurrent_buddy_split_merge_avoids_false_expansion_and_arena_full() {
    for ring_size in [4096usize, 1024 * 1024] {
        for max_rings in [1usize, 4] {
            let geo = BuddyGeometry::exact(nz(ring_size), nz(64)).unwrap();
            let arena = ElasticBuddyArena::builder(geo, nz(max_rings))
                .policy(ElasticPolicy::new().placement(PlacementPolicy::FirstFit))
                .page_size(PageSize::Unknown)
                .build()
                .unwrap();

            let threads = 4;
            let barrier = Arc::new(std::sync::Barrier::new(threads));
            let full_errors = Arc::new(AtomicUsize::new(0));
            let mut handles = Vec::with_capacity(threads);
            for _ in 0..threads {
                let a = arena.clone();
                let b = Arc::clone(&barrier);
                let errs = Arc::clone(&full_errors);
                handles.push(std::thread::spawn(move || {
                    b.wait();
                    for _ in 0..500 {
                        match a.allocate(nz(64)) {
                            Ok(buf) => drop(buf),
                            Err(AllocError::ArenaFull) => {
                                errs.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(other) => panic!("unexpected error: {other:?}"),
                        }
                    }
                }));
            }
            for h in handles {
                h.join().unwrap();
            }
            let m = arena.metrics();
            assert_eq!(m.bytes_live, 0);
            // Unoptimized debug builds on oversubscribed 2-vCPU CI runners can
            // preempt a thread mid-split longer than the 8-iteration spin window.
            let max_full = if cfg!(debug_assertions) { 10 } else { 0 };
            let max_exp = if cfg!(debug_assertions) { 2 } else { 0 };
            assert!(
                full_errors.load(Ordering::Relaxed) <= max_full,
                "unexpected false ArenaFull with max_rings={max_rings}: got {}, metrics={m:?}",
                full_errors.load(Ordering::Relaxed)
            );
            assert!(
                m.expansions <= max_exp,
                "unexpected false ring expansion with ring_size={ring_size}, max_rings={max_rings}: metrics={m:?}"
            );
        }
    }
}
