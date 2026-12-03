# Benchmarks

This page captures benchmark summaries for local and real-hardware runs.

## Environment

- Host: Apple M4 Max (laptop development baseline), 12 performance cores and 4 efficiency cores. Other processes were running.
- Date: 2026-12-01
- Code: `main` after the `0.7.0` release, default features
- Toolchain: rustc 1.100.0
- Runner: `mise run bench`
- Backend: Plotters (`Gnuplot not found`)

## Summary Tables

Each row is from 4 runs. `Time` is the median of the Criterion estimate of each run. `Range` is the lowest and the highest of the 4 estimates. `Throughput` is calculated from `Time`.

### Roundtrip

One thread allocates a buffer, writes `Case` bytes, freezes the buffer, and drops the `Bytes`.

| Benchmark | Case | Time | Range | Throughput |
| ---- | ---- | ---- | ---- | ---- |
| `fixed_roundtrip` | `256` | `58.1 ns` | `57.8 ns .. 58.9 ns` | `4.10 GiB/s` |
| `fixed_roundtrip` | `1024` | `78.4 ns` | `76.9 ns .. 79.2 ns` | `12.17 GiB/s` |
| `fixed_roundtrip` | `4096` | `144.3 ns` | `138.9 ns .. 147.2 ns` | `26.44 GiB/s` |
| `buddy_roundtrip` | `256` | `4.766 us` | `4.752 us .. 4.833 us` | `51.2 MiB/s` |
| `buddy_roundtrip` | `1024` | `1.188 us` | `1.172 us .. 1.215 us` | `822.4 MiB/s` |
| `buddy_roundtrip` | `4096` | `379.5 ns` | `363.8 ns .. 394.2 ns` | `10.05 GiB/s` |
| `buddy_roundtrip` | `16384` | `334.5 ns` | `327.4 ns .. 338.1 ns` | `45.62 GiB/s` |

The buddy arena of this benchmark is 64 MiB with 256-byte minimum blocks, and it has no other live block. Each allocation splits the top block down to the request size, and each drop merges the block back into the top block. After each merge step, the arena reads the free bitmap of that block size to find if a free block of that size remains. The bitmap for 256-byte blocks has 4096 words, and the bitmap for 16 KiB blocks has 64 words. This is the worst case for a small request. With other live blocks in the arena, a drop merges fewer levels.

### Contention

Each thread allocates, writes, freezes and drops in a loop, and all threads use one arena. The last number of `Case` is the number of threads. `hold_75pct` means that 75 percent of the capacity is allocated before the run and stays allocated. The fixed case writes 1024 bytes for each operation. The buddy case uses 8 request sizes from 192 bytes to 16 KiB in turn.

`Time` is the wall time for each operation, and `Throughput` is the total of all threads. The machine has 12 performance cores, so the rows with 16 threads have more threads than fast cores.

| Benchmark | Case | Time | Range | Throughput |
| ---- | ---- | ---- | ---- | ---- |
| `fixed_contention` | `slots_65536_hold_0pct/1` | `78.7 ns` | `77.5 ns .. 79.0 ns` | `12.71 Melem/s` |
| `fixed_contention` | `slots_65536_hold_0pct/4` | `195.7 ns` | `153.3 ns .. 211.7 ns` | `5.11 Melem/s` |
| `fixed_contention` | `slots_65536_hold_0pct/16` | `244.0 ns` | `239.4 ns .. 247.1 ns` | `4.10 Melem/s` |
| `fixed_contention` | `slots_65536_hold_75pct/1` | `78.3 ns` | `77.6 ns .. 79.0 ns` | `12.78 Melem/s` |
| `fixed_contention` | `slots_65536_hold_75pct/4` | `179.0 ns` | `159.8 ns .. 191.7 ns` | `5.59 Melem/s` |
| `fixed_contention` | `slots_65536_hold_75pct/16` | `242.4 ns` | `233.2 ns .. 244.2 ns` | `4.13 Melem/s` |
| `buddy_contention` | `arena_64mb_hold_0pct/1` | `1.338 us` | `1.331 us .. 1.374 us` | `747 Kelem/s` |
| `buddy_contention` | `arena_64mb_hold_0pct/4` | `633.2 ns` | `629.8 ns .. 645.0 ns` | `1.58 Melem/s` |
| `buddy_contention` | `arena_64mb_hold_0pct/16` | `408.2 ns` | `404.6 ns .. 442.4 ns` | `2.45 Melem/s` |
| `buddy_contention` | `arena_64mb_hold_50pct/1` | `1.297 us` | `1.287 us .. 1.314 us` | `771 Kelem/s` |
| `buddy_contention` | `arena_64mb_hold_50pct/4` | `608.6 ns` | `593.7 ns .. 617.0 ns` | `1.64 Melem/s` |
| `buddy_contention` | `arena_64mb_hold_50pct/16` | `387.1 ns` | `379.8 ns .. 415.5 ns` | `2.58 Melem/s` |

### Auto-spill

| Benchmark | Case | Time | Range | Throughput |
| ---- | ---- | ---- | ---- | ---- |
| `fixed_auto_spill` | `2048` | `98.9 ns` | `98.5 ns .. 101.8 ns` | `19.28 GiB/s` |
| `fixed_auto_spill` | `8192` | `314.7 ns` | `307.9 ns .. 322.3 ns` | `24.24 GiB/s` |

## Regenerating Reports

Generate fresh Criterion reports locally:

```sh
mise run bench
open target/criterion/report/index.html
```

## Real-Iron Benchmarks (k8s)

Source artifact: local unpacked output from a run on a K8S container with 40vCPU (A100-GPU class machine):

- Repeats: `3`
- Modes: `bench` and `bench:extreme`
- Extreme threads: `40`

The tables below are median throughput across the 3 repeats using the mid estimate from each Criterion run.

These tables came to this page on 2026-03-06. The runs are not repeated on the current code, so do not compare them with the local tables above.

### k8s Roundtrip + Auto-spill

| Benchmark | Case | Bench | Bench+Extreme |
| ---- | ---- | ---- | ---- |
| `fixed_roundtrip` | `256` | `1.623 GiB/s` | `1.643 GiB/s` |
| `fixed_roundtrip` | `1024` | `5.446 GiB/s` | `5.393 GiB/s` |
| `fixed_roundtrip` | `4096` | `12.981 GiB/s` | `12.469 GiB/s` |
| `buddy_roundtrip` | `256` | `40.814 MiB/s` | `40.886 MiB/s` |
| `buddy_roundtrip` | `1024` | `498.000 MiB/s` | `496.110 MiB/s` |
| `buddy_roundtrip` | `4096` | `4.103 GiB/s` | `4.076 GiB/s` |
| `buddy_roundtrip` | `16384` | `22.099 GiB/s` | `22.158 GiB/s` |
| `fixed_auto_spill` | `2048` | `8.343 GiB/s` | `8.443 GiB/s` |
| `fixed_auto_spill` | `8192` | `18.438 GiB/s` | `18.048 GiB/s` |

### k8s Contention

The values are the total of all threads. The benchmark of that date printed the total multiplied by the number of threads. The values below are the printed values divided by the number of threads.

| Benchmark | Case | Bench | Bench+Extreme |
| ---- | ---- | ---- | ---- |
| `fixed_contention` | `slots_65536_hold_0pct/1` | `5.456 Melem/s` | `5.468 Melem/s` |
| `fixed_contention` | `slots_65536_hold_0pct/4` | `3.864 Melem/s` | `3.787 Melem/s` |
| `fixed_contention` | `slots_65536_hold_0pct/40` | `6.933 Melem/s` | `6.828 Melem/s` |
| `fixed_contention` | `slots_65536_hold_75pct/1` | `5.460 Melem/s` | `5.474 Melem/s` |
| `fixed_contention` | `slots_65536_hold_75pct/4` | `3.894 Melem/s` | `3.847 Melem/s` |
| `fixed_contention` | `slots_65536_hold_75pct/40` | `7.015 Melem/s` | `6.835 Melem/s` |
| `buddy_contention` | `arena_64mb_hold_0pct/1` | `501.630 Kelem/s` | `502.040 Kelem/s` |
| `buddy_contention` | `arena_64mb_hold_0pct/4` | `1.153 Melem/s` | `1.169 Melem/s` |
| `buddy_contention` | `arena_64mb_hold_0pct/40` | `3.074 Melem/s` | `2.667 Melem/s` |
| `buddy_contention` | `arena_64mb_hold_50pct/1` | `511.930 Kelem/s` | `512.200 Kelem/s` |
| `buddy_contention` | `arena_64mb_hold_50pct/4` | `1.036 Melem/s` | `1.168 Melem/s` |
| `buddy_contention` | `arena_64mb_hold_50pct/40` | `3.073 Melem/s` | `3.425 Melem/s` |

