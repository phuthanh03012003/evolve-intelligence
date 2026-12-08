# Evolve Intelligence

Evolve Intelligence is an experimental CPU autotuner. Its first research question is whether a search method can find a correct, near-best matrix multiplication configuration with fewer evaluations than seeded random search or a simple heuristic. A later experiment will test whether benchmark history helps on held-out matrix sizes.

## Run the first benchmark

Requirements are Python 3.11 or newer, macOS or Linux, and a C11 compiler such as Clang or GCC. From the repository root:

```sh
PYTHONPATH=src python3 -m evolve benchmark --size 512 --seed 42 \
  --warmups 2 --repeats 7 --out artifacts/matmul.csv
```

The source checkout command uses only the Python standard library. To install the `evolve` command in a virtual environment:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
evolve benchmark --help
```

## Measurement protocol

- Each run fixes the matrix size, seed, compiler flags and input matrices. Both kernels use row-major double-precision matrices and a single thread.
- The C runner compares every result against the `ijk` reference using `atol=1e-10` and `rtol=1e-9`, rejecting non-finite values. The `ikj` candidate must pass an untimed check before the warm-ups.
- Each repetition measures both kernels in alternating order. The interval covers the kernel call. Allocation, output reset, compilation and verification happen outside that interval.
- The CLI reports median kernel time and the reference-to-candidate ratio when both medians are measurable. A zero duration in the CSV means the run fell below the timer resolution. The CSV contains every timed repetition, execution order, compiler and platform metadata, and a hash of the C sources. A failed build, timeout or verification returns a nonzero exit status. A successful benchmark atomically writes the requested CSV.

The first comparison measures two hand-written kernels under one protocol. To judge repeatability, rerun with the same arguments and a different output path. See the [first benchmark report](reports/first-benchmark.md) for a recorded run.

## Test

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -v
```
