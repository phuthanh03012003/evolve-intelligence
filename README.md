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

## Search configurations

```sh
PYTHONPATH=src python3 -m evolve optimize --spec configs/matmul.json \
  --planner random --planner-seed 7 --max-evaluations 6 --timeout 30 --baseline
```

The JSON spec separates the workload (including its input seed) from the candidate space. Use `null` for untiled kernels. All six loop orders support the untiled case, and `ikj` also supports positive tile sizes. The candidate compiler level can be `-O0` through `-O3`. The trusted reference uses fixed flags.

The random planner samples without replacement. The heuristic tries `ikj` first, prefers tiles near `min(size, 32)` (three 32-square double-precision tiles occupy 24 KiB), and then prefers higher compiler optimization. Canonical configuration IDs break ties. Exhaustive search follows the stable specification order. Use the same spec and evaluation cap when comparing planners. `exhaustive_complete` distinguishes a full sweep from a capped run.

Each attempted candidate, including a failure, uses one evaluation slot. A monotonic deadline includes planner setup, source snapshots, compilation, executable runs and cleanup. Blocking compiler and benchmark calls receive the remaining time. Output serialization occurs after the session. The optional baseline and up to two finalist confirmations (set with `--confirm`) share the deadline and have separate output records. Selection slots count selection attempts only.

The JSON output includes sample count, min, max, median and IQR (inclusive linear-interpolation quartiles, available with at least two samples). A zero timing is retained and counted as below timer resolution. A trial with a zero sample or an execution failure is excluded from ranking. Confirmation reruns the selected finalists using the same workload protocol and reports its ranking independently.

### Persist and reopen a session

Add `--db artifacts/experiments.db` to `optimize` to store returned sessions, including failed candidates and runs that stop at a cap or deadline. Use `evolve history --db artifacts/experiments.db` to list IDs, and pass `--session-id` to reopen one session. History opens existing Evolve databases read-only and rejects unrelated schemas. SQLite enables foreign keys and saves trial metadata and measurements in a single transaction. Each record includes the effective workload, candidate, phase, timestamps, compiler flags, input and planner seeds, protocol version, and source digest when available. A checkout revision can identify a committed tree. The digest identifies the actual C sources used, including edits in a working tree.
