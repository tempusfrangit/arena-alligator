use std::num::NonZeroUsize;
use std::thread;
use std::time::{Duration, Instant};

use arena_alligator::{
    AllocError, BuddyArena, BuddyGeometry, ElasticBuddyArena, ElasticFixedArena, ElasticPolicy,
    FixedArena, PageSize, PlacementPolicy,
};
use bytes::{BufMut, Bytes};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};

const FIXED_SLOT_CAPACITY: usize = 4096;
const FIXED_WRITE_LEN: usize = 1024;
const FIXED_SLOT_COUNT: usize = 65_536;
const ELASTIC_RINGS: usize = 4;
const ELASTIC_FIXED_RING_SLOTS: usize = FIXED_SLOT_COUNT / ELASTIC_RINGS;

const BUDDY_TOTAL_SIZE: usize = 64 * 1024 * 1024;
const ELASTIC_BUDDY_RING_SIZE: usize = BUDDY_TOTAL_SIZE / ELASTIC_RINGS;
const BUDDY_MIN_BLOCK: usize = 256;
const BUDDY_SIZES: [usize; 8] = [192, 768, 2048, 6144, 12_288, 3072, 512, 16_384];
const EXTREME_FLAG_ENV: &str = "ARENA_BENCH_EXTREME";
const EXTREME_THREADS_ENV: &str = "ARENA_BENCH_EXTREME_THREADS";

fn nz(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn contention_levels() -> Vec<usize> {
    let mut levels = vec![1, 4, thread::available_parallelism().map_or(8, usize::from)];
    if std::env::var_os(EXTREME_FLAG_ENV).is_some() {
        let extreme_threads = std::env::var(EXTREME_THREADS_ENV)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(40);
        levels.push(extreme_threads);
    }
    levels.sort_unstable();
    levels.dedup();
    levels
}

fn fixed_roundtrip(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixed_roundtrip");
    let arena = FixedArena::with_slot_capacity(nz(FIXED_SLOT_COUNT), nz(FIXED_SLOT_CAPACITY))
        .build()
        .unwrap();

    for len in [256usize, 1024, 4096] {
        group.throughput(Throughput::Bytes(len as u64));
        group.bench_with_input(BenchmarkId::from_parameter(len), &len, |b, &len| {
            b.iter(|| {
                let mut buf = arena.allocate().unwrap();
                buf.put_bytes(0xAB, len);
                let bytes = buf.freeze();
                black_box(bytes.len());
                drop(bytes);
            });
        });
    }

    group.finish();
}

fn buddy_roundtrip(c: &mut Criterion) {
    let mut group = c.benchmark_group("buddy_roundtrip");
    let arena = BuddyArena::builder(
        BuddyGeometry::exact(nz(BUDDY_TOTAL_SIZE), nz(BUDDY_MIN_BLOCK)).unwrap(),
    )
    .build()
    .unwrap();

    for len in [256usize, 1024, 4096, 16_384] {
        group.throughput(Throughput::Bytes(len as u64));
        group.bench_with_input(BenchmarkId::from_parameter(len), &len, |b, &len| {
            b.iter(|| {
                let mut buf = arena.allocate(nz(len)).unwrap();
                buf.put_bytes(0xCD, len);
                let bytes = buf.freeze();
                black_box(bytes.len());
                drop(bytes);
            });
        });
    }

    group.finish();
}

fn fixed_contention(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixed_contention");

    for hold_pct in [0usize, 75] {
        for threads in contention_levels() {
            let id = BenchmarkId::new(
                format!("slots_{FIXED_SLOT_COUNT}_hold_{hold_pct}pct"),
                threads,
            );
            // One iteration is one operation, and the threads share the
            // iterations. Thus the throughput is the total of all threads.
            group.throughput(Throughput::Elements(1));
            group.bench_with_input(id, &threads, |b, &threads| {
                let arena =
                    FixedArena::with_slot_capacity(nz(FIXED_SLOT_COUNT), nz(FIXED_SLOT_CAPACITY))
                        .build()
                        .unwrap();
                let held = hold_fixed_capacity(&arena, hold_pct);

                b.iter_custom(|iters| {
                    let elapsed = run_fixed_contention(arena.clone(), threads, iters as usize);
                    black_box(&held);
                    elapsed
                });
            });
        }
    }

    group.finish();
}

fn buddy_contention(c: &mut Criterion) {
    let mut group = c.benchmark_group("buddy_contention");

    for hold_pct in [0usize, 50] {
        for threads in contention_levels() {
            let id = BenchmarkId::new(
                format!("arena_{}mb_hold_{hold_pct}pct", BUDDY_TOTAL_SIZE >> 20),
                threads,
            );
            // See `fixed_contention`: the throughput is the total of all
            // threads.
            group.throughput(Throughput::Elements(1));
            group.bench_with_input(id, &threads, |b, &threads| {
                let arena = BuddyArena::builder(
                    BuddyGeometry::exact(nz(BUDDY_TOTAL_SIZE), nz(BUDDY_MIN_BLOCK)).unwrap(),
                )
                .build()
                .unwrap();
                let held = hold_buddy_capacity(&arena, hold_pct);

                b.iter_custom(|iters| {
                    let elapsed = run_buddy_contention(arena.clone(), threads, iters as usize);
                    black_box(&held);
                    elapsed
                });
            });
        }
    }

    group.finish();
}

fn fixed_auto_spill(c: &mut Criterion) {
    let mut group = c.benchmark_group("fixed_auto_spill");
    let arena = FixedArena::with_slot_capacity(nz(FIXED_SLOT_COUNT), nz(1024))
        .auto_spill()
        .build()
        .unwrap();

    for len in [2048usize, 8192] {
        group.throughput(Throughput::Bytes(len as u64));
        group.bench_with_input(BenchmarkId::from_parameter(len), &len, |b, &len| {
            b.iter(|| {
                let mut buf = arena.allocate().unwrap();
                buf.put_bytes(0xEF, len);
                let bytes = buf.freeze();
                black_box(bytes.len());
                drop(bytes);
            });
        });
    }

    group.finish();
}

fn hold_fixed_capacity(arena: &FixedArena, hold_pct: usize) -> Vec<Bytes> {
    let held_slots = FIXED_SLOT_COUNT * hold_pct / 100;
    let mut held = Vec::with_capacity(held_slots);

    for _ in 0..held_slots {
        let buf = arena.allocate().unwrap();
        held.push(buf.freeze());
    }

    held
}

fn hold_buddy_capacity(arena: &BuddyArena, hold_pct: usize) -> Vec<Bytes> {
    let target = BUDDY_TOTAL_SIZE * hold_pct / 100;
    let mut held = Vec::new();
    let mut used = 0usize;

    while used + 1024 <= target {
        let mut buf = arena.allocate(nz(1024)).unwrap();
        buf.put_bytes(0x11, 1024);
        used += buf.capacity();
        held.push(buf.freeze());
    }

    held
}

fn run_fixed_contention(arena: FixedArena, threads: usize, iters: usize) -> Duration {
    let start = Instant::now();
    let mut handles = Vec::with_capacity(threads);

    for thread_idx in 0..threads {
        let arena = arena.clone();
        let per_thread = per_thread_iters(iters, threads, thread_idx);
        handles.push(thread::spawn(move || {
            for _ in 0..per_thread {
                let mut buf = alloc_fixed_retry(&arena);
                buf.put_bytes(0x5A, FIXED_WRITE_LEN);
                let bytes = buf.freeze();
                black_box(bytes.len());
                drop(bytes);
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    start.elapsed()
}

fn run_buddy_contention(arena: BuddyArena, threads: usize, iters: usize) -> Duration {
    let start = Instant::now();
    let mut handles = Vec::with_capacity(threads);

    for thread_idx in 0..threads {
        let arena = arena.clone();
        let per_thread = per_thread_iters(iters, threads, thread_idx);
        handles.push(thread::spawn(move || {
            let mut next = thread_idx % BUDDY_SIZES.len();
            for _ in 0..per_thread {
                let len = BUDDY_SIZES[next];
                next = (next + 1) % BUDDY_SIZES.len();

                let mut buf = alloc_buddy_retry(&arena, len);
                buf.put_bytes(0x7C, len);
                let bytes = buf.freeze();
                black_box(bytes.len());
                drop(bytes);
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    start.elapsed()
}

fn alloc_fixed_retry(arena: &FixedArena) -> arena_alligator::Buffer {
    loop {
        match arena.allocate() {
            Ok(buf) => return buf,
            Err(AllocError::ArenaFull) => std::hint::spin_loop(),
            Err(other) => panic!("unexpected allocation error: {other}"),
        }
    }
}

fn alloc_buddy_retry(arena: &BuddyArena, len: usize) -> arena_alligator::Buffer {
    loop {
        match arena.allocate(nz(len)) {
            Ok(buf) => return buf,
            Err(AllocError::ArenaFull) => std::hint::spin_loop(),
            Err(other) => panic!("unexpected allocation error: {other}"),
        }
    }
}

fn alloc_elastic_fixed_retry(arena: &ElasticFixedArena) -> arena_alligator::Buffer {
    loop {
        match arena.allocate() {
            Ok(buf) => return buf,
            Err(AllocError::ArenaFull) => std::hint::spin_loop(),
            Err(other) => panic!("unexpected allocation error: {other}"),
        }
    }
}

fn alloc_elastic_buddy_retry(arena: &ElasticBuddyArena, len: usize) -> arena_alligator::Buffer {
    loop {
        match arena.allocate(nz(len)) {
            Ok(buf) => return buf,
            Err(AllocError::ArenaFull) => std::hint::spin_loop(),
            Err(other) => panic!("unexpected allocation error: {other}"),
        }
    }
}

fn elastic_fixed_roundtrip(c: &mut Criterion) {
    let mut group = c.benchmark_group("elastic_fixed_roundtrip");
    let arena = ElasticFixedArena::with_slot_capacity(
        nz(ELASTIC_FIXED_RING_SLOTS),
        nz(FIXED_SLOT_CAPACITY),
        nz(ELASTIC_RINGS),
    )
    .build()
    .unwrap();

    for len in [256usize, 1024, 4096] {
        group.throughput(Throughput::Bytes(len as u64));
        group.bench_with_input(BenchmarkId::from_parameter(len), &len, |b, &len| {
            b.iter(|| {
                let mut buf = arena.allocate().unwrap();
                buf.put_bytes(0xAB, len);
                let bytes = buf.freeze();
                black_box(bytes.len());
                drop(bytes);
            });
        });
    }

    group.finish();
}

fn elastic_buddy_roundtrip(c: &mut Criterion) {
    let mut group = c.benchmark_group("elastic_buddy_roundtrip");
    let geo = BuddyGeometry::exact(nz(ELASTIC_BUDDY_RING_SIZE), nz(BUDDY_MIN_BLOCK)).unwrap();
    let arena = ElasticBuddyArena::builder(geo, nz(ELASTIC_RINGS))
        .build()
        .unwrap();

    for len in [256usize, 1024, 4096, 16_384] {
        group.throughput(Throughput::Bytes(len as u64));
        group.bench_with_input(BenchmarkId::from_parameter(len), &len, |b, &len| {
            b.iter(|| {
                let mut buf = arena.allocate(nz(len)).unwrap();
                buf.put_bytes(0xCD, len);
                let bytes = buf.freeze();
                black_box(bytes.len());
                drop(bytes);
            });
        });
    }

    group.finish();
}

fn elastic_fixed_contention(c: &mut Criterion) {
    let mut group = c.benchmark_group("elastic_fixed_contention");

    for (policy_name, placement) in [
        ("round_robin", PlacementPolicy::RoundRobin),
        ("first_fit", PlacementPolicy::FirstFit),
    ] {
        for threads in contention_levels() {
            let id = BenchmarkId::new(format!("{policy_name}_4rings_2open"), threads);
            group.throughput(Throughput::Elements(1));
            group.bench_with_input(id, &threads, |b, &threads| {
                let arena = ElasticFixedArena::with_slot_capacity(
                    nz(ELASTIC_FIXED_RING_SLOTS),
                    nz(FIXED_SLOT_CAPACITY),
                    nz(ELASTIC_RINGS),
                )
                .policy(ElasticPolicy::new().placement(placement))
                .build()
                .unwrap();

                // Hold 90% of ring 0 so ring 1 is open and stays open under
                // steady contention, exercising multi-ring placement.
                let hold_slots = ELASTIC_FIXED_RING_SLOTS * 9 / 10;
                let mut held = Vec::with_capacity(hold_slots);
                for _ in 0..hold_slots {
                    let mut buf = arena.allocate().unwrap();
                    buf.put_u8(0x11);
                    held.push(buf.freeze());
                }
                assert!(arena.metrics().active_rings >= 2);

                b.iter_custom(|iters| {
                    let start = Instant::now();
                    let mut handles = Vec::with_capacity(threads);
                    for thread_idx in 0..threads {
                        let arena = arena.clone();
                        let per_thread = per_thread_iters(iters as usize, threads, thread_idx);
                        handles.push(thread::spawn(move || {
                            for _ in 0..per_thread {
                                let mut buf = alloc_elastic_fixed_retry(&arena);
                                buf.put_bytes(0x5A, FIXED_WRITE_LEN);
                                let bytes = buf.freeze();
                                black_box(bytes.len());
                                drop(bytes);
                            }
                        }));
                    }
                    for handle in handles {
                        handle.join().unwrap();
                    }
                    black_box(&held);
                    start.elapsed()
                });
            });
        }
    }

    group.finish();
}

fn elastic_buddy_contention(c: &mut Criterion) {
    let mut group = c.benchmark_group("elastic_buddy_contention");

    for threads in contention_levels() {
        let id = BenchmarkId::new("round_robin_4rings_2open", threads);
        group.throughput(Throughput::Elements(1));
        group.bench_with_input(id, &threads, |b, &threads| {
            let geo =
                BuddyGeometry::exact(nz(ELASTIC_BUDDY_RING_SIZE), nz(BUDDY_MIN_BLOCK)).unwrap();
            let arena = ElasticBuddyArena::builder(geo, nz(ELASTIC_RINGS))
                .build()
                .unwrap();

            // Hold 90% of ring 0 so ring 1 is open during steady contention.
            let target = ELASTIC_BUDDY_RING_SIZE * 9 / 10;
            let mut held = Vec::new();
            let mut used = 0usize;
            while used + 16_384 <= target {
                let mut buf = arena.allocate(nz(16_384)).unwrap();
                buf.put_bytes(0x11, 16_384);
                used += buf.capacity();
                held.push(buf.freeze());
            }
            assert!(arena.metrics().active_rings >= 2);

            b.iter_custom(|iters| {
                let start = Instant::now();
                let mut handles = Vec::with_capacity(threads);
                for thread_idx in 0..threads {
                    let arena = arena.clone();
                    let per_thread = per_thread_iters(iters as usize, threads, thread_idx);
                    handles.push(thread::spawn(move || {
                        let mut next = thread_idx % BUDDY_SIZES.len();
                        for _ in 0..per_thread {
                            let len = BUDDY_SIZES[next];
                            next = (next + 1) % BUDDY_SIZES.len();
                            let mut buf = alloc_elastic_buddy_retry(&arena, len);
                            buf.put_bytes(0x7C, len);
                            let bytes = buf.freeze();
                            black_box(bytes.len());
                            drop(bytes);
                        }
                    }));
                }
                for handle in handles {
                    handle.join().unwrap();
                }
                black_box(&held);
                start.elapsed()
            });
        });
    }

    group.finish();
}

fn elastic_ring_lifecycle(c: &mut Criterion) {
    let mut group = c.benchmark_group("elastic_ring_lifecycle");

    // Measure O(1) quiesce -> Weak::upgrade() reopen (zero OS allocation).
    group.bench_function("quiesce_reopen_o1", |b| {
        let arena = ElasticFixedArena::with_slot_capacity(nz(2), nz(4096), nz(2))
            .policy(
                ElasticPolicy::new()
                    .expand_threshold_bps(8_000)
                    .quiesce_threshold_bps(7_500)
                    .expand_backoff_ops(0)
                    .min_ring_hold_ops(0)
                    .placement(PlacementPolicy::FirstFit),
            )
            .page_size(PageSize::Unknown)
            .build()
            .unwrap();
        // Fill ring 0 -> expand ring 1, then pin ring 1 with one live slot.
        let r0_a = arena.allocate().unwrap();
        let r0_b = arena.allocate().unwrap();
        let _r1_pin = arena.allocate().unwrap();
        // Drop both ring-0 slots -> total live = 1/2 = 50% < 75% -> ring 1 quiesces.
        drop((r0_a, r0_b));
        assert_eq!(arena.metrics().quiescing_rings, 1);

        b.iter(|| {
            // `_r1_pin` keeps total_live = 1 on Quiescing ring 1; allocating
            // one slot on ring 0 brings total_live to 2/2 = 100% -> O(1) reopen
            // ring 1, then dropping it returns to 50% -> quiesce ring 1 again.
            let a = arena.allocate().unwrap();
            black_box(&a);
            drop(a);
        });
        assert!(arena.metrics().reopens > 0);
    });

    // Measure full 1 MiB ring heap provision + quiesce + drop (no prefault).
    group.bench_function("expand_drop_1mb_unfaulted", |b| {
        let arena = ElasticFixedArena::with_slot_capacity(nz(256), nz(4096), nz(2))
            .policy(
                ElasticPolicy::new()
                    .expand_threshold_bps(8_000)
                    .quiesce_threshold_bps(7_500)
                    .expand_backoff_ops(0)
                    .min_ring_hold_ops(0)
                    .placement(PlacementPolicy::FirstFit),
            )
            .page_size(PageSize::Unknown)
            .build()
            .unwrap();
        // Hold 204/256 slots (79.68% < 80%).
        let mut base = Vec::with_capacity(204);
        for _ in 0..204 {
            base.push(arena.allocate().unwrap());
        }
        assert_eq!(arena.metrics().active_rings, 1);

        b.iter(|| {
            // 205/256 = 80.08% >= 80% -> provisions 1 MiB ring 1; dropping a
            // batch of 14 slots brings live to 191/256 = 74.6% < 75% -> drops ring 1.
            let trigger = arena.allocate().unwrap();
            black_box(&trigger);
            drop(trigger);
            base.truncate(191);
            while base.len() < 204 {
                base.push(arena.allocate().unwrap());
            }
        });
        let m = arena.metrics();
        assert!(m.expansions > 0 && m.drops > 0);
    });

    group.finish();
}

/// Steady-state single-ring allocate-and-drop across small vs large `max_rings`
/// ceilings. Utilization scanning must remain O(active/draining rings), not
/// O(`max_rings`).
fn elastic_max_rings_scaling(c: &mut Criterion) {
    let mut group = c.benchmark_group("elastic_max_rings_scaling");
    for max_rings in [4usize, 4096] {
        let arena = ElasticFixedArena::with_slot_capacity(nz(64), nz(1024), nz(max_rings))
            .page_size(PageSize::Unknown)
            .build()
            .unwrap();
        group.bench_with_input(
            BenchmarkId::from_parameter(max_rings),
            &max_rings,
            |b, _| {
                b.iter(|| {
                    let buf = arena.allocate().unwrap();
                    black_box(buf);
                });
            },
        );
        assert_eq!(arena.metrics().active_rings, 1);
    }

    // Post-burst case: open all 4,096 rings, then quiesce back to 1 active ring
    // while keeping 1 ring pinned draining (`quiescing_rings == 1`). With 4
    // slots per ring, 1 pinned + 1 timed allocation stays at 50% (< 80% expand
    // threshold), so ring 1 stays quiescing throughout the benchmark.
    {
        let arena = ElasticFixedArena::with_slot_capacity(nz(4), nz(64), nz(4096))
            .policy(
                ElasticPolicy::new()
                    .expand_threshold_bps(8_000)
                    .quiesce_threshold_bps(7_500)
                    .expand_backoff_ops(0)
                    .min_ring_hold_ops(0)
                    .placement(PlacementPolicy::FirstFit),
            )
            .page_size(PageSize::Unknown)
            .build()
            .unwrap();
        // Fill all 4,096 rings (16,384 slots total).
        let mut held = Vec::with_capacity(16_384);
        for _ in 0..16_384 {
            held.push(arena.allocate().unwrap());
        }
        assert_eq!(arena.metrics().active_rings, 4096);
        // Keep one allocation on ring 1 pinned (`held[4]` is on ring 1 under
        // FirstFit) and drop everything else so rings 2..4096 drop while ring 1
        // stays `Quiescing` (`active_rings == 1`, `quiescing_rings == 1`).
        let pinned = held.swap_remove(4);
        drop(held);
        let m = arena.metrics();
        assert_eq!(m.active_rings, 1);
        assert_eq!(m.quiescing_rings, 1);

        group.bench_function("4096_post_burst_1_draining", |b| {
            b.iter(|| {
                let buf = arena.allocate().unwrap();
                black_box(buf);
            });
        });
        assert_eq!(arena.metrics().reopens, 0);
        drop(pinned);
    }
    group.finish();
}

fn per_thread_iters(total: usize, threads: usize, thread_idx: usize) -> usize {
    let base = total / threads;
    let extra = usize::from(thread_idx < total % threads);
    base + extra
}

criterion_group!(
    allocator_benches,
    fixed_roundtrip,
    buddy_roundtrip,
    fixed_contention,
    buddy_contention,
    fixed_auto_spill,
    elastic_fixed_roundtrip,
    elastic_buddy_roundtrip,
    elastic_fixed_contention,
    elastic_buddy_contention,
    elastic_ring_lifecycle,
    elastic_max_rings_scaling
);
criterion_main!(allocator_benches);
