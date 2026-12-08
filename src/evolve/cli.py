"""Build and run the first reproducible matmul comparison."""

import argparse
import csv
import os
from pathlib import Path
import sys
import tempfile

from . import runner
from .domain import Budget, Candidate, TrialResult, WorkloadSpec


MEASUREMENT_FIELDS = ("repetition", "order", "variant", "runtime_ns")


def write_csv(path: Path, metadata: dict, trials: tuple[TrialResult, ...]) -> None:
    rows = sorted(
        (sample.repetition, sample.order, trial.candidate.value, sample.runtime_ns)
        for trial in trials
        for sample in trial.measurements
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, [*metadata, *MEASUREMENT_FIELDS])
            writer.writeheader()
            for row in rows:
                writer.writerow({**metadata, **dict(zip(MEASUREMENT_FIELDS, row, strict=True))})
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def benchmark(workload: WorkloadSpec, budget: Budget, *, cc: str, out: Path) -> None:
    result = runner.run_paired(workload, budget, cc=cc)
    trials = result.trials
    write_csv(out, result.metadata, trials)
    medians = {trial.candidate: trial.median_ns for trial in trials}
    for kernel, duration in medians.items():
        result = f"{duration / 1_000_000:.6f} ms" if duration else "below timer resolution"
        print(f"{kernel.value}: {result} median (VALID)")
    if all(medians.values()):
        ratio = medians[Candidate.REFERENCE_IJK] / medians[Candidate.CANDIDATE_IKJ]
        print(f"Reference/candidate runtime ratio: {ratio:.3f}x")
    print(f"Wrote {sum(len(trial.measurements) for trial in trials)} timings to {out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evolve")
    commands = parser.add_subparsers(dest="command", required=True)
    matmul = commands.add_parser("benchmark", help="compare two CPU matmul kernels")
    matmul.add_argument("--size", type=int, default=WorkloadSpec.size)
    matmul.add_argument("--seed", type=int, default=WorkloadSpec.seed)
    matmul.add_argument("--warmups", type=int, default=WorkloadSpec.warmups)
    matmul.add_argument("--repeats", type=int, default=WorkloadSpec.repeats)
    matmul.add_argument("--cc", default="cc", help="C compiler executable")
    matmul.add_argument("--timeout", type=float, default=Budget.max_wall_s,
                        help="benchmark timeout in seconds")
    matmul.add_argument("--out", type=Path, default=Path("artifacts/matmul.csv"))
    args = parser.parse_args(argv)
    try:
        workload = WorkloadSpec(size=args.size, seed=args.seed, warmups=args.warmups,
                                repeats=args.repeats)
        budget = Budget(max_wall_s=args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    try:
        benchmark(workload, budget, cc=args.cc, out=args.out)
    except (OSError, ValueError) as exc:
        print(f"evolve: {exc}", file=sys.stderr)
        return 1
    return 0
