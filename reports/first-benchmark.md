# First CPU matrix multiplication benchmark

On December 7, 2026, Evolve measured two hand-written, single-threaded C kernels on one arm64 macOS host with Apple Clang 17.0.0. Both used `-O3 -ffp-contract=off`, the same seeded inputs, and double precision. The benchmark ran three times with `n=512`, seed 42, two warm-ups and seven timed repetitions per kernel in each run. Every timed result passed the numerical check against the reference.

| Run | Reference `ijk` median (ms) | Candidate `ikj` median (ms) | Reference / candidate |
| --- | ---: | ---: | ---: |
| 1 | 94.076 | 16.144 | 5.827× |
| 2 | 94.251 | 16.132 | 5.842× |
| 3 | 95.586 | 16.475 | 5.802× |

Across the 21 measurements per variant, the reference ranged from 93.086 to 96.214 ms and the candidate ranged from 15.704 to 16.567 ms. These measurements compare two loop orders on this host and workload. The dataset contains one input seed. It supports an initial check of correctness and timing repeatability.

## Reproduce

```sh
for run in 1 2 3; do
  PYTHONPATH=src python3 -m evolve benchmark --size 512 --seed 42 \
    --warmups 2 --repeats 7 --out "artifacts/matmul-run-$run.csv" || break
done
```
