"""Build and run the first reproducible matmul comparison."""

import argparse
import csv
import hashlib
import os
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from .domain import Budget, Candidate, Measurement, TrialResult, WorkloadSpec


KERNEL_DIR = Path(__file__).with_name("kernels")
SOURCES = ("benchmark.c", "reference.c", "candidate.c")
# The C executable emits these kernels in this order on the first pair.
KERNELS = (Candidate.REFERENCE_IJK, Candidate.CANDIDATE_IKJ)
COMPILE_FLAGS = ("-std=c11", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror")
MEASUREMENT_FIELDS = ("repetition", "order", "variant", "runtime_ns")


def run_command(command: list[str], timeout: float, stage: str) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{stage} timed out after {timeout:g} seconds") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise ValueError(f"{stage} failed: {detail}")
    return result.stdout


def parse_trials(stdout: str, workload: WorkloadSpec) -> tuple[TrialResult, ...]:
    rows = list(csv.reader(stdout.splitlines()))
    if len(rows) != workload.repeats * len(KERNELS):
        raise ValueError("benchmark returned an unexpected number of measurements")

    measurements: dict[Candidate, list[Measurement]] = {kernel: [] for kernel in KERNELS}
    for index, row in enumerate(rows):
        repetition, order = divmod(index, len(KERNELS))
        kernel = KERNELS[(repetition + order + workload.warmups) % len(KERNELS)]
        if len(row) != 4 or row[:3] != [str(repetition + 1), str(order + 1), kernel.value]:
            raise ValueError("benchmark returned an unexpected measurement sequence")
        if not row[3].isascii() or not row[3].isdigit():
            raise ValueError("benchmark returned an invalid runtime")
        measurements[kernel].append(Measurement(repetition + 1, order + 1, int(row[3])))
    return tuple(TrialResult(kernel, tuple(samples)) for kernel, samples in measurements.items())


def cpu_model() -> str:
    if sys.platform == "darwin":
        try:
            return run_command(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], 2, "CPU lookup").strip()
        except (OSError, ValueError):
            pass
    if sys.platform.startswith("linux"):
        try:
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                name, _, value = line.partition(":")
                if name.strip() == "model name":
                    return value.strip()
        except OSError:
            pass
    return platform.processor() or platform.machine()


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
    if len(KERNELS) > budget.max_evaluations:
        raise ValueError(f"the comparison requires {len(KERNELS)} kernel evaluations")
    compiler = shutil.which(cc)
    if compiler is None:
        raise ValueError(f"C compiler not found: {cc}")
    compiler_version = run_command([compiler, "--version"], 5, "compiler version").partition("\n")[0]

    # Build from the same source snapshot that the CSV identifies.
    with tempfile.TemporaryDirectory(prefix="evolve-") as directory:
        build = Path(directory)
        source_hash = hashlib.sha256()
        for name in (*SOURCES, "matmul.h"):
            source = (KERNEL_DIR / name).read_bytes()
            source_hash.update(name.encode() + b"\0" + source + b"\0")
            (build / name).write_bytes(source)
        executable = build / "matmul"
        run_command(
            [compiler, *COMPILE_FLAGS, *(str(build / name) for name in SOURCES),
             "-lm", "-o", str(executable)],
            30,
            "build",
        )
        stdout = run_command(
            [str(executable), str(workload.size), str(workload.seed),
             str(workload.warmups), str(workload.repeats)],
            budget.max_wall_s,
            "benchmark",
        )

    trials = parse_trials(stdout, workload)
    metadata = {
        "size": workload.size,
        "seed": workload.seed,
        "warmups_per_variant": workload.warmups,
        "repeats_per_variant": workload.repeats,
        "status": "VALID",
        "cpu": cpu_model(),
        "machine": platform.machine(),
        "os": platform.platform(),
        "compiler": compiler,
        "compiler_version": compiler_version,
        "compiler_flags": " ".join(COMPILE_FLAGS),
        "source_sha256": source_hash.hexdigest(),
    }
    write_csv(out, metadata, trials)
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
