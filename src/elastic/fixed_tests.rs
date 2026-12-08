use core::alloc::Layout;
use core::num::NonZeroUsize;
use core::ptr::NonNull;

use alloc::vec::Vec;
use bytes::BufMut;

use crate::sync::Arc;
use crate::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use crate::{
    AllocError, BuildError, Dealloc, ElasticFixedArena, ElasticPolicy, HeapDealloc, InitPolicy,
    PageSize, PlacementPolicy, RingRegion, RingSpec,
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
}

#[test]
fn basic_expand_freeze_and_quiesce_drop_lifecycle() {
    let arena = ElasticFixedArena::with_slot_capacity(nz(10), nz(64), nz(3))
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    assert_eq!(arena.slot_capacity(), 64);
    assert_eq!(arena.max_rings(), 3);
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().active_capacity, 640);

    // Allocate 7 slots (70%) -> stays at 1 ring.
    let mut frozen = Vec::new();
    for i in 0..7u8 {
        let mut buf = arena.allocate().unwrap();
        buf.put_slice(&[i; 16]);
        frozen.push(buf.freeze());
    }
    assert_eq!(arena.metrics().active_rings, 1);

    // 8th slot hits 80% -> preemptively expands ring 1!
    let mut buf = arena.allocate().unwrap();
    buf.put_slice(b"ring-trigger");
    frozen.push(buf.freeze());

    let m = arena.metrics();
    assert_eq!(m.active_rings, 2);
    assert_eq!(m.active_capacity, 1280);
    assert_eq!(m.expansions, 1);
    assert_eq!(m.allocations_ok, 8);
    assert_eq!(m.frozen, 8);
    assert_eq!(m.bytes_live, 8 * 64);

    // Allocate more slots spanning both rings, up to 3 rings max (30 slots).
    for _ in 0..22 {
        let mut b = arena.allocate().unwrap();
        b.put_u32(42);
        frozen.push(b.freeze());
    }
    assert_eq!(arena.metrics().active_rings, 3);
    assert_eq!(arena.metrics().expansions, 2);

    // Exhausted at max_rings = 3 -> ArenaFull.
    assert_eq!(arena.allocate().unwrap_err(), AllocError::ArenaFull);
    assert_eq!(arena.metrics().allocations_failed, 1);

    // Drop all frozen Bytes -> cascades quiesce & drops rings 2 and 1 cleanly!
    drop(frozen);
    let m = arena.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.draining_capacity, 0);
    assert_eq!(m.drops, 2);
    assert_eq!(m.bytes_live, 0);
    assert_eq!(m.frees, 30);
}

#[test]
fn frozen_bytes_pins_quiescing_ring_until_drop_and_allows_o1_reopen() {
    let arena = ElasticFixedArena::with_slot_capacity(nz(10), nz(64), nz(2))
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    // Fill ring 0 (10 slots) + 1 slot on ring 1.
    let mut ring0_bytes = Vec::new();
    for _ in 0..10 {
        let mut b = arena.allocate().unwrap();
        b.put_slice(b"base");
        ring0_bytes.push(b.freeze());
    }
    assert_eq!(arena.metrics().active_rings, 2);
    let mut b1 = arena.allocate().unwrap();
    b1.put_slice(b"pinned-on-ring-1");
    let ring1_pin = b1.freeze();

    // Drop ring 0 allocations -> total_live = 1 < 75% of 10 -> ring 1 quiesces
    // but stays alive because `ring1_pin` holds a strong `RingArc`!
    drop(ring0_bytes);
    let m = arena.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 1);
    assert_eq!(m.draining_capacity, 640);
    assert_eq!(m.drops, 0);
    assert_eq!(&ring1_pin[..], b"pinned-on-ring-1");

    // Spike load back to 80% (1 live on ring 1 + 7 new on ring 0 = 8/10) ->
    // re-opens ring 1 in O(1) without a new expansion!
    let mut burst = Vec::new();
    for _ in 0..7 {
        let mut b = arena.allocate().unwrap();
        b.put_u8(1);
        burst.push(b.freeze());
    }
    let m = arena.metrics();
    assert_eq!(m.active_rings, 2);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.reopens, 1);
    assert_eq!(m.expansions, 1);

    // Drop burst + pin -> ring 1 quiesces and actually drops now.
    drop(burst);
    drop(ring1_pin);
    let m = arena.metrics();
    assert_eq!(m.active_rings, 1);
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.drops, 1);
}

#[test]
fn init_policy_zero_scrubs_before_custom_dealloc_runs() {
    struct ScrubCheckDealloc {
        layout: Layout,
        all_zero_on_dealloc: Arc<AtomicBool>,
        dealloc_count: Arc<AtomicUsize>,
    }

    // SAFETY: Frees `ptr` using the matching `Layout` after verifying bytes.
    unsafe impl Dealloc for ScrubCheckDealloc {
        unsafe fn dealloc(self, ptr: *mut u8, len: usize) {
            // SAFETY: Memory is still valid and exclusively owned until freed below.
            let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
            let all_zero = slice.iter().all(|&b| b == 0);
            if !all_zero {
                self.all_zero_on_dealloc.store(false, Ordering::SeqCst);
            }
            self.dealloc_count.fetch_add(1, Ordering::SeqCst);
            // SAFETY: Matches `alloc::alloc::alloc_zeroed(self.layout)`.
            unsafe { alloc::alloc::dealloc(ptr, self.layout) };
        }
    }

    let all_zero = Arc::new(AtomicBool::new(true));
    let dealloc_count = Arc::new(AtomicUsize::new(0));

    let z = Arc::clone(&all_zero);
    let d = Arc::clone(&dealloc_count);

    // SAFETY: Provider allocates zeroed aligned heap memory with matching Dealloc.
    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(4), nz(64), nz(2))
            .init_policy(InitPolicy::Zero)
            .policy(fast_policy().placement(PlacementPolicy::FirstFit))
            .with_provider(
                move |spec: RingSpec| -> Result<RingRegion<ScrubCheckDealloc>, ()> {
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    // SAFETY: non-zero layout.
                    let ptr = NonNull::new(alloc::alloc::alloc_zeroed(layout)).ok_or(())?;
                    Ok(RingRegion {
                        ptr,
                        len: spec.total_size,
                        dealloc: ScrubCheckDealloc {
                            layout,
                            all_zero_on_dealloc: Arc::clone(&z),
                            dealloc_count: Arc::clone(&d),
                        },
                        meta: (),
                    })
                },
            )
            .build()
            .unwrap()
    };

    // Allocate 5 slots (opens ring 1) and fill every byte with secret 0xAA.
    let mut bufs = Vec::new();
    for _ in 0..5 {
        let mut b = arena.allocate().unwrap();
        b.put_bytes(0xAA, 64);
        bufs.push(b.freeze());
    }
    assert_eq!(arena.metrics().active_rings, 2);

    // Drop all buffers -> ring 1 drops, and `ScrubCheckDealloc` verifies all
    // bytes of ring 1 were scrubbed to 0 before deallocation!
    drop(bufs);
    assert_eq!(dealloc_count.load(Ordering::SeqCst), 1);
    assert!(all_zero.load(Ordering::SeqCst));

    // Dropping the arena frees ring 0, also verified all-zero.
    drop(arena);
    assert_eq!(dealloc_count.load(Ordering::SeqCst), 2);
    assert!(all_zero.load(Ordering::SeqCst));
}

#[test]
fn custom_provider_exposes_per_ring_meta_and_handles_failure() {
    #[derive(Debug, PartialEq, Eq)]
    struct RdmaMeta {
        ring_index: usize,
        lkey: u32,
    }

    let fail_ring_2 = Arc::new(AtomicBool::new(true));
    let fail_flag = Arc::clone(&fail_ring_2);

    // SAFETY: Provider allocates aligned heap memory with matching HeapDealloc.
    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(3))
            .alignment(64)
            .policy(fast_policy().placement(PlacementPolicy::FirstFit))
            .with_provider(
                move |spec: RingSpec| -> Result<RingRegion<HeapDealloc, RdmaMeta>, &'static str> {
                    if spec.ring_index == 2 && fail_flag.load(Ordering::Relaxed) {
                        return Err("transient rdma reg_mr failure");
                    }
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    // SAFETY: non-zero layout.
                    let ptr = NonNull::new(alloc::alloc::alloc(layout)).ok_or("oom")?;
                    Ok(RingRegion {
                        ptr,
                        len: spec.total_size,
                        dealloc: HeapDealloc::new(layout),
                        meta: RdmaMeta {
                            ring_index: spec.ring_index,
                            lkey: 0x1000 + spec.ring_index as u32,
                        },
                    })
                },
            )
            .build()
            .unwrap()
    };

    // First 2 buffers land on ring 0 (FirstFit).
    let b0 = arena.allocate().unwrap();
    assert_eq!(
        b0.ring_meta::<RdmaMeta>(),
        Some(&RdmaMeta {
            ring_index: 0,
            lkey: 0x1000
        })
    );
    // Wrong type returns None.
    assert_eq!(b0.ring_meta::<u64>(), None);

    let b1 = arena.allocate().unwrap();
    assert_eq!(b1.ring_meta::<RdmaMeta>().unwrap().ring_index, 0);

    // 3rd buffer lands on ring 1 with ring 1's metadata.
    let b2 = arena.allocate().unwrap();
    assert_eq!(
        b2.ring_meta::<RdmaMeta>(),
        Some(&RdmaMeta {
            ring_index: 1,
            lkey: 0x1001
        })
    );
    let b3 = arena.allocate().unwrap();
    assert_eq!(b3.ring_meta::<RdmaMeta>().unwrap().ring_index, 1);

    // Ring 2 fails provisioning -> returns ArenaFull without wedging slot 2.
    assert_eq!(arena.allocate().unwrap_err(), AllocError::ArenaFull);

    // Clear the failure -> ring 2 now provisions cleanly!
    fail_ring_2.store(false, Ordering::Relaxed);
    let b4 = arena.allocate().unwrap();
    assert_eq!(
        b4.ring_meta::<RdmaMeta>(),
        Some(&RdmaMeta {
            ring_index: 2,
            lkey: 0x1002
        })
    );

    drop((b0, b1, b2, b3, b4));
}

#[test]
fn auto_spill_releases_slot_and_clears_ring_meta() {
    #[derive(Debug, PartialEq, Eq)]
    struct Tag(u32);

    // SAFETY: Provider allocates aligned heap memory with matching HeapDealloc.
    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(2), nz(16), nz(2))
            .auto_spill()
            .policy(fast_policy())
            .with_provider(
                |spec: RingSpec| -> Result<RingRegion<HeapDealloc, Tag>, ()> {
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    let ptr = NonNull::new(alloc::alloc::alloc(layout)).ok_or(())?;
                    Ok(RingRegion {
                        ptr,
                        len: spec.total_size,
                        dealloc: HeapDealloc::new(layout),
                        meta: Tag(spec.ring_index as u32),
                    })
                },
            )
            .build()
            .unwrap()
    };

    let mut buf = arena.allocate().unwrap();
    assert_eq!(buf.ring_meta::<Tag>(), Some(&Tag(0)));
    buf.put_slice(&[7u8; 32]); // exceeds 16-byte slot -> spills to heap
    assert!(buf.is_spilled());
    // Spilled buffer is heap-backed, so it must NOT report ring metadata.
    assert_eq!(buf.ring_meta::<Tag>(), None);
    assert_eq!(arena.metrics().spills, 1);
    assert_eq!(arena.metrics().bytes_live, 0);

    let bytes = buf.freeze();
    assert_eq!(bytes.len(), 32);
    assert!(bytes.iter().all(|&b| b == 7));
}

#[test]
fn expansion_coefficient_scales_rings_and_rejects_invalid_values() {
    // Reject invalid coefficients at build time.
    for bad in [0.5, 0.0, -1.0, f64::NAN, f64::INFINITY] {
        let err = ElasticFixedArena::with_slot_capacity(nz(4), nz(64), nz(3))
            .expansion_coefficient(bad)
            .page_size(PageSize::Unknown)
            .build()
            .unwrap_err();
        assert_eq!(err, BuildError::InvalidElasticPolicy);
    }

    // 1.5x growth from 3 slots: ring 0 = 3, ring 1 = ceil(4.5) = 5, ring 2 = ceil(7.5) = 8.
    let arena = ElasticFixedArena::with_slot_capacity(nz(3), nz(64), nz(3))
        .expansion_coefficient(1.5)
        .policy(fast_policy())
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    assert_eq!(arena.metrics().active_capacity, 3 * 64);

    // Allocate 3 + 5 + 8 = 16 slots across all 3 rings.
    let mut bufs = Vec::new();
    for _ in 0..16 {
        bufs.push(arena.allocate().unwrap());
    }
    assert_eq!(arena.metrics().active_rings, 3);
    assert_eq!(arena.metrics().active_capacity, 16 * 64);
    assert_eq!(arena.allocate().unwrap_err(), AllocError::ArenaFull);
    drop(bufs);
}

#[test]
fn provider_failure_on_base_ring_returns_build_error() {
    // SAFETY: Provider always returns Err.
    let err = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(4), nz(64), nz(2))
            .with_provider(
                |_: RingSpec| -> Result<RingRegion<HeapDealloc>, &'static str> {
                    Err("init failed")
                },
            )
            .build()
            .unwrap_err()
    };
    assert_eq!(err, BuildError::ProviderFailed);
}

#[cfg(feature = "hazmat-raw-access")]
#[test]
fn hazmat_raw_elastic_fixed_arena_exposes_ring_meta_and_freezes() {
    #[derive(Debug, PartialEq, Eq)]
    struct IoUringMeta {
        buf_group: u16,
    }

    // SAFETY: Provider allocates aligned heap memory with matching HeapDealloc.
    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
            .hazmat_raw_access()
            .policy(fast_policy().placement(PlacementPolicy::FirstFit))
            .with_provider(
                |spec: RingSpec| -> Result<RingRegion<HeapDealloc, IoUringMeta>, ()> {
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    let ptr = NonNull::new(alloc::alloc::alloc(layout)).ok_or(())?;
                    Ok(RingRegion {
                        ptr,
                        len: spec.total_size,
                        dealloc: HeapDealloc::new(layout),
                        meta: IoUringMeta {
                            buf_group: 10 + spec.ring_index as u16,
                        },
                    })
                },
            )
            .build()
            .unwrap()
    };

    let r0 = arena.raw_alloc().unwrap();
    assert_eq!(
        r0.ring_meta::<IoUringMeta>(),
        Some(&IoUringMeta { buf_group: 10 })
    );
    let r1 = arena.raw_alloc().unwrap();
    let mut r2 = arena.raw_alloc().unwrap();
    assert_eq!(
        r2.ring_meta::<IoUringMeta>(),
        Some(&IoUringMeta { buf_group: 11 })
    );

    // Write into r2 and freeze safely.
    // SAFETY: Writing within `r2`'s 64-byte slot before freezing 0..5.
    let bytes = unsafe {
        core::ptr::copy_nonoverlapping(b"hello".as_ptr(), r2.as_mut_ptr(), 5);
        r2.freeze(0..5).unwrap()
    };
    assert_eq!(&bytes[..], b"hello");

    drop((r0, r1, bytes));
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().drops, 1);
}

#[cfg(all(feature = "std", not(loom), not(miri)))]
#[test]
fn concurrent_elastic_fixed_arena_stress() {
    let arena = ElasticFixedArena::with_slot_capacity(nz(16), nz(128), nz(4))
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
            for step in 0..150 {
                if let Ok(mut buf) = arena.allocate() {
                    buf.put_bytes(tid, 64);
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
fn invalid_provider_region_runs_dealloc_without_leaking() {
    struct TrackedDealloc {
        layout: Layout,
        original_ptr: *mut u8,
        deallocs: Arc<AtomicUsize>,
    }

    // SAFETY: `original_ptr` was allocated with `layout`.
    unsafe impl Send for TrackedDealloc {}
    unsafe impl Sync for TrackedDealloc {}

    unsafe impl Dealloc for TrackedDealloc {
        unsafe fn dealloc(self, _ptr: *mut u8, _len: usize) {
            self.deallocs.fetch_add(1, Ordering::SeqCst);
            // SAFETY: Matches `alloc::alloc::alloc(self.layout)`.
            unsafe { alloc::alloc::dealloc(self.original_ptr, self.layout) };
        }
    }

    // Case 1: misaligned pointer on ring 0 build -> `InvalidAlignment`, dealloc runs!
    let deallocs = Arc::new(AtomicUsize::new(0));
    let d1 = Arc::clone(&deallocs);
    let err = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
            .alignment(64)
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

    // Case 2: undersized region on ring 1 runtime expansion -> ArenaFull, dealloc runs!
    let deallocs2 = Arc::new(AtomicUsize::new(0));
    let d2 = Arc::clone(&deallocs2);
    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
            .policy(fast_policy())
            .with_provider(
                move |spec: RingSpec| -> Result<RingRegion<TrackedDealloc>, ()> {
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    let base = alloc::alloc::alloc(layout);
                    let ptr = NonNull::new(base).ok_or(())?;
                    let reported_len = if spec.ring_index == 1 {
                        spec.total_size - 1
                    } else {
                        spec.total_size
                    };
                    Ok(RingRegion {
                        ptr,
                        len: reported_len,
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

    // Ring 0 slot fills; preemptive expand triggers ring 1 undersized rejection.
    let b0 = arena.allocate().unwrap();
    assert_eq!(deallocs2.load(Ordering::SeqCst), 1);
    assert_eq!(arena.allocate().unwrap_err(), AllocError::ArenaFull);
    assert_eq!(deallocs2.load(Ordering::SeqCst), 2);
    drop(b0);
    drop(arena);
    assert_eq!(deallocs2.load(Ordering::SeqCst), 3);
}

#[cfg(feature = "std")]
#[test]
fn panicking_provider_during_preemptive_expand_releases_slot_and_live_counter() {
    let should_panic = Arc::new(AtomicBool::new(true));
    let flag = Arc::clone(&should_panic);

    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
            .policy(fast_policy())
            .with_provider(
                move |spec: RingSpec| -> Result<RingRegion<HeapDealloc>, ()> {
                    if spec.ring_index == 1 && flag.load(Ordering::Relaxed) {
                        panic!("provider boom on ring 1");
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

    // Slot 1/2 (50%): does not expand.
    let b0 = arena.allocate().unwrap();
    // Slot 2/2 (100% >= 80%): triggers preemptive expand on ring 1 -> panics!
    // Unwinding must drop the newly constructed `Buffer` so slot 2 is released
    // and `bytes_live` drops back to 64 (only `b0` live).
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| arena.allocate()));
    assert!(res.is_err());

    let m = arena.metrics();
    assert_eq!(m.bytes_live, 64);
    assert_eq!(m.allocations_ok, 2);
    assert_eq!(m.frees, 1);

    // Clear panic -> slot 2 is reclaimable and ring 1 expands cleanly.
    should_panic.store(false, Ordering::Relaxed);
    let b1 = arena.allocate().unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    drop((b0, b1));
    assert_eq!(arena.metrics().bytes_live, 0);
    assert_eq!(arena.metrics().allocations_ok, arena.metrics().frees);
}

#[test]
fn auto_spill_on_expansion_ring_drops_quiescing_ring_immediately() {
    let arena = ElasticFixedArena::with_slot_capacity(nz(2), nz(16), nz(2))
        .auto_spill()
        .init_policy(InitPolicy::Zero)
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    // Fill ring 0 (2 slots), then allocate 1 buffer on ring 1.
    let b0 = arena.allocate().unwrap();
    let b1 = arena.allocate().unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    let mut b_ring1 = arena.allocate().unwrap();
    b_ring1.put_slice(&[0x55u8; 16]);

    // Release ring 0 slots (total_live = 1/2 = 50% < 75%) -> ring 1 enters Quiescing.
    drop((b0, b1));
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().quiescing_rings, 1);
    assert_eq!(arena.metrics().drops, 0);

    // Trigger spill on `b_ring1` while keeping `b_ring1` alive!
    // Dropping `Buffer::owner` inside `do_spill` must let ring 1 drop IMMEDIATELY.
    b_ring1.put_u8(0x66);
    assert!(b_ring1.is_spilled());
    let m = arena.metrics();
    assert_eq!(m.quiescing_rings, 0);
    assert_eq!(m.draining_capacity, 0);
    assert_eq!(m.drops, 1);
    assert_eq!(m.spills, 1);
    assert_eq!(m.bytes_live, 0);

    let bytes = b_ring1.freeze();
    assert_eq!(bytes.len(), 17);
    assert_eq!(bytes[16], 0x66);
}

#[test]
fn dropping_arena_with_live_buffers_and_frozen_bytes_scrubs_and_deallocs_cleanly() {
    let arena = ElasticFixedArena::with_slot_capacity(nz(2), nz(32), nz(2))
        .init_policy(InitPolicy::Zero)
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    let mut b0 = arena.allocate().unwrap();
    b0.put_slice(b"ring0-buf");
    let mut b1 = arena.allocate().unwrap();
    b1.put_slice(b"ring0-frozen");
    let f1 = b1.freeze();
    let mut b2 = arena.allocate().unwrap();
    b2.put_slice(b"ring1-frozen");
    let f2 = b2.freeze();

    // Drop the arena handle while buffers and frozen Bytes from both rings live.
    drop(arena);
    assert_eq!(&f1[..], b"ring0-frozen");
    assert_eq!(&f2[..], b"ring1-frozen");
    drop((b0, f1, f2));
}

#[test]
fn empty_freeze_releases_and_quiesces_immediately() {
    let arena = ElasticFixedArena::with_slot_capacity(nz(2), nz(32), nz(2))
        .init_policy(InitPolicy::Zero)
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    let b0 = arena.allocate().unwrap();
    let b1 = arena.allocate().unwrap();
    let b2 = arena.allocate().unwrap();
    assert_eq!(arena.metrics().active_rings, 2);

    drop((b0, b1));
    // Empty freeze on ring 1's buffer releases the slot immediately and drops ring 1.
    let empty = b2.freeze();
    assert!(empty.is_empty());
    assert_eq!(arena.metrics().active_rings, 1);
    assert_eq!(arena.metrics().quiescing_rings, 0);
    assert_eq!(arena.metrics().drops, 1);
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[test]
fn init_policy_zero_scrubs_dirty_provider_memory_on_cold_alloc_and_return() {
    struct VerifyAllZeroDealloc {
        layout: Layout,
        all_zero: Arc<AtomicBool>,
    }

    unsafe impl Dealloc for VerifyAllZeroDealloc {
        unsafe fn dealloc(self, ptr: *mut u8, len: usize) {
            let slice = unsafe { core::slice::from_raw_parts(ptr, len) };
            if !slice.iter().all(|&b| b == 0) {
                self.all_zero.store(false, Ordering::SeqCst);
            }
            unsafe { alloc::alloc::dealloc(ptr, self.layout) };
        }
    }

    let all_zero = Arc::new(AtomicBool::new(true));
    let flag = Arc::clone(&all_zero);

    // Provider fills backing memory with dirty 0xDE bytes.
    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(1), nz(32), nz(1))
            .init_policy(InitPolicy::Zero)
            .with_provider(
                move |spec: RingSpec| -> Result<RingRegion<VerifyAllZeroDealloc>, ()> {
                    let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
                    let ptr = alloc::alloc::alloc(layout);
                    let nn = NonNull::new(ptr).ok_or(())?;
                    core::ptr::write_bytes(ptr, 0xDE, spec.total_size);
                    Ok(RingRegion {
                        ptr: nn,
                        len: spec.total_size,
                        dealloc: VerifyAllZeroDealloc {
                            layout,
                            all_zero: Arc::clone(&flag),
                        },
                        meta: (),
                    })
                },
            )
            .build()
            .unwrap()
    };

    let mut b = arena.allocate().unwrap();
    // Cold zeroing must have wiped the dirty 0xDE bytes before handoff.
    let chunk = b.chunk_mut();
    // SAFETY: `InitPolicy::Zero` initialized all 32 bytes of the slot to 0.
    let raw = unsafe { core::slice::from_raw_parts(chunk.as_mut_ptr(), chunk.len()) };
    assert!(raw.iter().all(|&byte| byte == 0));
    b.put_bytes(0xAA, 32);
    drop(b);
    drop(arena);
    assert!(all_zero.load(Ordering::SeqCst));
}

#[test]
fn overflow_geometry_and_ceil_mul_boundary() {
    // Huge `max_rings` must return `SizeOverflow`, never panic/abort in `Vec::with_capacity`.
    let err = ElasticFixedArena::with_slot_capacity(nz(16), nz(64), NonZeroUsize::MAX)
        .page_size(PageSize::Unknown)
        .build()
        .unwrap_err();
    assert_eq!(err, BuildError::SizeOverflow);

    let err = ElasticFixedArena::with_slot_capacity(nz(2), NonZeroUsize::MAX, nz(2))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap_err();
    assert_eq!(err, BuildError::SizeOverflow);

    let err = ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
        .alignment(3)
        .page_size(PageSize::Unknown)
        .build()
        .unwrap_err();
    assert_eq!(err, BuildError::InvalidAlignment);

    // Exact 2^usize::BITS boundary check in `ceil_mul_usize`.
    assert_eq!(
        crate::elastic::fixed::ceil_mul_usize(1usize << (usize::BITS - 1), 2.0),
        None
    );
}

#[test]
fn ring_meta_unit_and_standalone_return_none() {
    // Standalone FixedArena has no ring_meta.
    let fixed = crate::FixedArena::with_slot_capacity(nz(2), nz(32))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();
    let b = fixed.allocate().unwrap();
    assert_eq!(b.ring_meta::<()>(), None);
    assert_eq!(b.ring_meta::<u32>(), None);

    // Default-provisioned ElasticFixedArena has no ring_meta (even for `()`).
    let elastic = ElasticFixedArena::with_slot_capacity(nz(2), nz(32), nz(2))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();
    let eb = elastic.allocate().unwrap();
    assert_eq!(eb.ring_meta::<()>(), None);
    assert_eq!(eb.ring_meta::<u32>(), None);
}

#[test]
fn init_policy_zero_cold_uninitialized_fixed_rings() {
    // Default heap-backed ElasticFixedArena allocates backing memory via
    // `alloc::alloc::alloc` (genuinely uninitialized under Miri). Cold zeroing
    // on both base and expanded rings must initialize via `MaybeUninit<u8>`.
    let arena = ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
        .init_policy(InitPolicy::Zero)
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .page_size(PageSize::Unknown)
        .build()
        .unwrap();

    let mut b0 = arena.allocate().unwrap();
    let mut b1 = arena.allocate().unwrap();
    for buf in [&mut b0, &mut b1] {
        let chunk = buf.chunk_mut();
        // SAFETY: `InitPolicy::Zero` cold-zeroed the entire slot.
        let bytes = unsafe { core::slice::from_raw_parts(chunk.as_mut_ptr(), chunk.len()) };
        assert!(bytes.iter().all(|&b| b == 0));
    }
    drop((b0, b1));
}

#[cfg(feature = "std")]
#[test]
fn init_policy_zero_warm_slot_rollback_on_provider_panic() {
    let panic_ring1 = Arc::new(AtomicBool::new(false));
    let panic_flag = Arc::clone(&panic_ring1);
    let provider = move |spec: RingSpec| -> Result<RingRegion<HeapDealloc>, ()> {
        if spec.ring_index == 1 && panic_flag.load(Ordering::SeqCst) {
            panic!("simulated ring 1 provider panic on warm slot reuse");
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let ptr = unsafe { alloc::alloc::alloc(layout) };
        let nn = NonNull::new(ptr).ok_or(())?;
        Ok(RingRegion {
            ptr: nn,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(2))
            .init_policy(InitPolicy::Zero)
            .policy(
                fast_policy()
                    .expand_threshold_bps(8_000)
                    .quiesce_threshold_bps(5_000)
                    .placement(PlacementPolicy::FirstFit),
            )
            .page_size(PageSize::Unknown)
            .with_provider(provider)
            .build()
            .unwrap()
    };

    // Warm slot 0: allocate + drop sets its `zeroed_bitmap` bit permanently.
    let first = arena.allocate().unwrap();
    drop(first);
    assert_eq!(arena.metrics().active_rings, 1);

    // Reusing warm slot 0 triggers preemptive expansion into ring 1 -> panics.
    // `ClaimedSlotGuard::drop` must mark `zeroed_bitmap` idempotently without
    // hitting the debug `double free` assertion during unwind.
    panic_ring1.store(true, Ordering::SeqCst);
    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| arena.allocate()));
    assert!(unwound.is_err());
    assert_eq!(arena.metrics().bytes_live, 0);

    panic_ring1.store(false, Ordering::SeqCst);
    let recovered = arena.allocate().unwrap();
    drop(recovered);
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[test]
fn ring_meta_drops_before_dealloc() {
    let events = Arc::new(core::sync::atomic::AtomicUsize::new(0));
    struct OrderMeta(Arc<core::sync::atomic::AtomicUsize>);
    impl Drop for OrderMeta {
        fn drop(&mut self) {
            // Must observe `0` (meta drops BEFORE dealloc runs) and set `1`.
            assert_eq!(self.0.swap(1, Ordering::SeqCst), 0);
        }
    }
    struct OrderDealloc {
        layout: Layout,
        events: Arc<core::sync::atomic::AtomicUsize>,
    }
    unsafe impl crate::Dealloc for OrderDealloc {
        unsafe fn dealloc(self, ptr: *mut u8, _len: usize) {
            // Must observe `1` (meta already dropped) and set `2`.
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
        ElasticFixedArena::with_slot_capacity(nz(1), nz(64), nz(1))
            .page_size(PageSize::Unknown)
            .with_provider(provider)
            .build()
            .unwrap()
    };
    drop(arena);
    assert_eq!(events.load(Ordering::SeqCst), 2);
}

#[test]
fn default_page_size_auto_prefaults_expanded_rings() {
    let arena = ElasticFixedArena::with_slot_capacity(nz(1), nz(4096), nz(2))
        .policy(fast_policy().placement(PlacementPolicy::FirstFit))
        .build()
        .unwrap();
    let b0 = arena.allocate().unwrap();
    let b1 = arena.allocate().unwrap();
    assert_eq!(arena.metrics().active_rings, 2);
    drop((b0, b1));
    assert_eq!(arena.metrics().bytes_live, 0);
}

#[test]
fn provider_failure_records_metric_and_backs_off_preemptive_expand() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let provider = move |spec: RingSpec| -> Result<RingRegion<HeapDealloc>, ()> {
        if spec.ring_index == 1 {
            calls_cb.fetch_add(1, Ordering::SeqCst);
            return Err(());
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let ptr = unsafe { alloc::alloc::alloc(layout) };
        let nn = NonNull::new(ptr).ok_or(())?;
        Ok(RingRegion {
            ptr: nn,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(10), nz(64), nz(2))
            .policy(
                ElasticPolicy::new()
                    .expand_threshold_bps(8_000)
                    .quiesce_threshold_bps(5_000)
                    .burst_override_bps(9_500)
                    .expand_backoff_ops(16)
                    .min_ring_hold_ops(0)
                    .placement(PlacementPolicy::FirstFit),
            )
            .page_size(PageSize::Unknown)
            .with_provider(provider)
            .build()
            .unwrap()
    };

    // Hold 7/10 slots (70%).
    let mut held: Vec<_> = (0..7).map(|_| arena.allocate().unwrap()).collect();
    assert_eq!(calls.load(Ordering::SeqCst), 0);

    // 8th slot crosses 80% -> provider called once, fails, arms backoff(16).
    let b8 = arena.allocate().unwrap();
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(arena.metrics().provision_failures, 1);

    // Next 5 alloc+drop cycles at 80% (< 95% burst override) stay inside
    // backoff and do NOT re-invoke the failing provider.
    drop(b8);
    for _ in 0..5 {
        let b = arena.allocate().unwrap();
        drop(b);
    }
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(arena.metrics().provision_failures, 1);
    held.clear();
}

#[test]
fn full_arena_failing_provider_backs_off_retry_storm() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    let provider = move |spec: RingSpec| -> Result<RingRegion<HeapDealloc>, ()> {
        if spec.ring_index == 1 {
            calls_cb.fetch_add(1, Ordering::SeqCst);
            return Err(());
        }
        let layout = Layout::from_size_align(spec.total_size, spec.alignment).unwrap();
        let ptr = unsafe { alloc::alloc::alloc(layout) };
        let nn = NonNull::new(ptr).ok_or(())?;
        Ok(RingRegion {
            ptr: nn,
            len: spec.total_size,
            dealloc: HeapDealloc::new(layout),
            meta: (),
        })
    };

    let arena = unsafe {
        ElasticFixedArena::with_slot_capacity(nz(2), nz(64), nz(2))
            .policy(ElasticPolicy::new().placement(PlacementPolicy::FirstFit))
            .page_size(PageSize::Unknown)
            .with_provider(provider)
            .build()
            .unwrap()
    };

    let b0 = arena.allocate().unwrap();
    let mut b1 = arena.allocate().unwrap();
    // 1,000 allocations on a full arena must back off instead of calling the
    // failing provider 1,000 times.
    for _ in 0..1_000 {
        assert_eq!(arena.allocate().unwrap_err(), AllocError::ArenaFull);
    }
    let after_full = calls.load(Ordering::SeqCst);
    assert!(
        after_full <= 5,
        "expected <= 5 provider calls on 1000 full allocs, got {after_full}"
    );

    // 1,000 free-one, allocate-one cycles must also stay backed off.
    for _ in 0..1_000 {
        drop(b1);
        b1 = arena.allocate().unwrap();
    }
    let total_calls = calls.load(Ordering::SeqCst);
    assert!(
        total_calls <= 10,
        "expected <= 10 total provider calls across 2000 cycles, got {total_calls}"
    );
    assert_eq!(arena.metrics().provision_failures, total_calls as u64);
    drop((b0, b1));
}
