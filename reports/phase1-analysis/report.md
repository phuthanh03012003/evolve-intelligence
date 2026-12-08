# Phase 1 benchmark analysis

Snapshot ID: `c099dc1abd24720009d75ae50b33e5aa7139d01597be586368cb9a1445948e00`

The snapshot covers 6 sessions, 96 trials, 672 timed repetitions and 1 environment(s). Matrix sizes: 64, 128, 256. Input seeds: 42, 123.

## Runtime and variability

![Runtime distributions](runtime-distributions.svg)

The distribution plot uses positive raw times from valid trials, on a log axis. It pools configurations within each size, environment, and timing protocol. The configuration table keeps workload IDs, loop orders, tile sizes and compiler levels separate.

| Environment | Workload | Size / seed | Warm-ups / repeats | Trials | Timings | Failed | Unrankable | Median within-trial IQR / median |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `2b1a77c5` | `c8d0dd65` | 64 / 42 | 2 / 7 | 16 | 112 | 0 | 0 | 1.0% |
| `2b1a77c5` | `e0319cc9` | 64 / 123 | 2 / 7 | 16 | 112 | 0 | 0 | 1.4% |
| `2b1a77c5` | `ba21e992` | 128 / 42 | 2 / 7 | 16 | 112 | 0 | 0 | 8.7% |
| `2b1a77c5` | `c6c8e50a` | 128 / 123 | 2 / 7 | 16 | 112 | 0 | 0 | 9.1% |
| `2b1a77c5` | `3be2e4f9` | 256 / 42 | 2 / 7 | 16 | 112 | 0 | 0 | 6.0% |
| `2b1a77c5` | `648b06e4` | 256 / 123 | 2 / 7 | 16 | 112 | 0 | 0 | 2.6% |

Statuses: VALID 96

See [configuration summaries](configuration-summary.csv) for the per-configuration counts and variability. IQR uses inclusive quartiles within each trial. The table above takes the median of the per-configuration relative IQR summaries.

## Matched configuration effects

Each ratio divides a reference setting's median by the compared setting's median. Pairs fix workload, environment, source, reference flags and the other configuration fields. The rows summarize available matched pairs and are descriptive.

| Environment | Size | Feature | Setting | Reference | Pairs | Median ratio |
| --- | ---: | --- | --- | --- | ---: | ---: |
| `2b1a77c5` | 64 | loop order | `ikj` | `ijk` | 4 | 4.06× |
| `2b1a77c5` | 64 | loop order | `jik` | `ijk` | 4 | 0.96× |
| `2b1a77c5` | 64 | loop order | `jki` | `ijk` | 4 | 0.34× |
| `2b1a77c5` | 64 | loop order | `kij` | `ijk` | 4 | 4.12× |
| `2b1a77c5` | 64 | loop order | `kji` | `ijk` | 4 | 0.80× |
| `2b1a77c5` | 64 | optimization | `-O3` | `-O2` | 16 | 1.01× |
| `2b1a77c5` | 64 | tile size | `16` | `untiled` | 4 | 0.33× |
| `2b1a77c5` | 64 | tile size | `32` | `untiled` | 4 | 0.47× |
| `2b1a77c5` | 128 | loop order | `ikj` | `ijk` | 4 | 4.09× |
| `2b1a77c5` | 128 | loop order | `jik` | `ijk` | 4 | 1.03× |
| `2b1a77c5` | 128 | loop order | `jki` | `ijk` | 4 | 0.32× |
| `2b1a77c5` | 128 | loop order | `kij` | `ijk` | 4 | 3.26× |
| `2b1a77c5` | 128 | loop order | `kji` | `ijk` | 4 | 0.78× |
| `2b1a77c5` | 128 | optimization | `-O3` | `-O2` | 16 | 0.98× |
| `2b1a77c5` | 128 | tile size | `16` | `untiled` | 4 | 0.56× |
| `2b1a77c5` | 128 | tile size | `32` | `untiled` | 4 | 0.79× |
| `2b1a77c5` | 256 | loop order | `ikj` | `ijk` | 4 | 3.80× |
| `2b1a77c5` | 256 | loop order | `jik` | `ijk` | 4 | 0.92× |
| `2b1a77c5` | 256 | loop order | `jki` | `ijk` | 4 | 0.15× |
| `2b1a77c5` | 256 | loop order | `kij` | `ijk` | 4 | 3.67× |
| `2b1a77c5` | 256 | loop order | `kji` | `ijk` | 4 | 0.17× |
| `2b1a77c5` | 256 | optimization | `-O3` | `-O2` | 16 | 1.00× |
| `2b1a77c5` | 256 | tile size | `16` | `untiled` | 4 | 0.66× |
| `2b1a77c5` | 256 | tile size | `32` | `untiled` | 4 | 0.87× |

## Search convergence

![Planner replay](convergence.svg)

The replay uses 6 exhaustive sessions with at least one rankable trial. Random planner seeds: 7, 19, 37. Heuristic and exhaustive orders are deterministic. Each attempt reuses the recorded result for the proposed configuration, including failed attempts. The curve shows the median percentage above the best measured configuration in each session. Attempts before a rankable result are absent from the plotted aggregate. See [per-attempt replay](convergence.csv) for the complete histories.

## Phase 2 split and limits

For the held-out-size experiment, reserve all rows at **256** for the final test. Use sizes **64, 128** for development. Keep all repetitions and input seeds for a size together. Collect additional development sizes before tuning model hyperparameters.

Start with matrix size, loop order, tile size and compiler optimization as features. Use the measured trial median as the target. Compare candidate ranking against a fixed heuristic and seeded random search at equal attempt caps.

This is an exploratory CPU snapshot. Compiler and hardware coverage are limited. The fixed collection order and one-pass trials leave cache, thermal, and background-load effects uncontrolled. Offline replay shares one observed table across planners and does not measure live search overhead or fresh timing variability. Reconfirm finalists on real runs.
