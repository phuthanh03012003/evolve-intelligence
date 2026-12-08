"""Compile and run the C benchmark and collect typed results."""

import csv
from dataclasses import dataclass
from enum import StrEnum
import hashlib
from pathlib import Path
import platform
import shutil
from statistics import median, quantiles
import subprocess
import sys
import tempfile
from time import monotonic
from typing import Callable

from .config import CandidateConfig, LOOP_ORDERS
from .domain import Budget, Candidate, Measurement, TrialResult, WorkloadSpec
from .provenance import environment_limits


KERNEL_DIR = Path(__file__).with_name("kernels")
SOURCES = ("benchmark.c", "reference.c", "candidate.c")
# The C executable emits these kernels in this order on the first pair.
KERNELS = (Candidate.REFERENCE_IJK, Candidate.CANDIDATE_IKJ)
COMPILE_FLAGS = ("-std=c11", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror")

@dataclass(frozen=True)
class PairedRun:
    trials: tuple[TrialResult, ...]
    metadata: dict[str, int | str]


class TrialStatus(StrEnum):
    VALID = "VALID"
    INCORRECT = "INCORRECT"
    BUILD_ERROR = "BUILD_ERROR"
    TIMEOUT = "TIMEOUT"
    CRASH = "CRASH"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    RESOURCE_LIMIT = "RESOURCE_LIMIT"


@dataclass(frozen=True)
class TrialOutcome:
    candidate: CandidateConfig
    workload: WorkloadSpec
    status: TrialStatus
    stage: str
    environment: dict[str, str | int | None]
    measurements: tuple[Measurement, ...] = ()
    diagnostic: str | None = None
    trial_id: str | None = None
    started_at: str | None = None
    finished_at: str | None = None

    @property
    def summary(self) -> "RuntimeSummary":
        durations = [sample.runtime_ns for sample in self.measurements]
        if not durations:
            return RuntimeSummary(0, None, None, None, None, 0)
        quartiles = quantiles(durations, n=4, method="inclusive") if len(durations) > 1 else None
        return RuntimeSummary(
            len(durations), median(durations), min(durations), max(durations),
            quartiles[2] - quartiles[0] if quartiles else None, durations.count(0),
        )

    @property
    def objective_ns(self) -> int | float | None:
        summary = self.summary
        if self.status != TrialStatus.VALID or summary.below_resolution:
            return None
        return summary.median_ns


@dataclass(frozen=True)
class RuntimeSummary:
    samples: int
    median_ns: int | float | None
    min_ns: int | None
    max_ns: int | None
    iqr_ns: float | None
    below_resolution: int


class CommandError(ValueError):
    def __init__(self, stage: str, message: str, returncode: int | None = None):
        super().__init__(message)
        self.stage = stage
        self.returncode = returncode


def run_command(command: list[str], timeout: float, stage: str) -> str:
    if timeout <= 0:
        raise CommandError(stage, f"{stage} timed out before launch")
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise CommandError(stage, f"{stage} timed out after {timeout:g} seconds") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise CommandError(stage, f"{stage} failed: {detail}", result.returncode)
    return result.stdout


def snapshot_sources(build: Path) -> str:
    source_hash = hashlib.sha256()
    for name in (*SOURCES, "matmul.h"):
        source = (KERNEL_DIR / name).read_bytes()
        source_hash.update(name.encode() + b"\0" + source + b"\0")
        (build / name).write_bytes(source)
    return source_hash.hexdigest()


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


def cpu_model(timeout: float = 2) -> str:
    if sys.platform == "darwin":
        try:
            return run_command(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], timeout, "CPU lookup").strip()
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


def run_paired(workload: WorkloadSpec, budget: Budget, *, cc: str = "cc") -> PairedRun:
    """Run the legacy comparison without printing or writing output files."""
    if len(KERNELS) > budget.max_evaluations:
        raise ValueError(f"the comparison requires {len(KERNELS)} kernel evaluations")
    compiler = shutil.which(cc)
    if compiler is None:
        raise ValueError(f"C compiler not found: {cc}")
    compiler_version = run_command([compiler, "--version"], 5, "compiler version").partition("\n")[0]

    # Build from the same source snapshot that the CSV identifies.
    with tempfile.TemporaryDirectory(prefix="evolve-") as directory:
        build = Path(directory)
        source_hash = snapshot_sources(build)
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
        "source_sha256": source_hash,
    }
    return PairedRun(trials, metadata)


def run_candidate(
    workload: WorkloadSpec,
    candidate: CandidateConfig,
    *,
    cc: str = "cc",
    remaining: Callable[[], float] | None = None,
) -> TrialOutcome:
    """Evaluate one candidate against the separately compiled trusted reference."""
    return _run_single(workload, candidate, cc, remaining, "candidate")


def run_baseline(
    workload: WorkloadSpec,
    *,
    cc: str = "cc",
    remaining: Callable[[], float] | None = None,
) -> TrialOutcome:
    """Measure the trusted reference explicitly under the single-kernel protocol."""
    return _run_single(workload, CandidateConfig("ijk"), cc, remaining, "baseline")


def _run_single(workload, candidate, cc, remaining, role) -> TrialOutcome:
    if remaining is None:
        deadline = monotonic() + Budget.max_wall_s

        def remaining():
            return deadline - monotonic()

    candidate_flags = tuple(
        candidate.optimization if flag == "-O3" else flag for flag in COMPILE_FLAGS
    ) + (
        f"-DEVOLVE_LOOP_ORDER={LOOP_ORDERS.index(candidate.loop_order)}",
        f"-DEVOLVE_TILE_SIZE={candidate.tile_size or 0}",
    )
    environment = {
        **environment_limits(),
        "cpu": cpu_model(min(remaining(), 2)),
        "machine": platform.machine(),
        "os": platform.platform(),
        "compiler": None,
        "requested_compiler": cc,
        "compiler_version": None,
        "source_sha256": None,
        "reference_flags": " ".join(COMPILE_FLAGS),
        "candidate_flags": " ".join(candidate_flags),
    }
    stage = "build"
    try:
        with tempfile.TemporaryDirectory(prefix="evolve-") as directory:
            build = Path(directory)
            environment["source_sha256"] = snapshot_sources(build)
            compiler = shutil.which(cc)
            if compiler is None:
                raise ValueError(f"C compiler not found: {cc}")
            environment["compiler"] = compiler
            version = run_command([compiler, "--version"], remaining(), stage)
            environment["compiler_version"] = version.partition("\n")[0]
            objects = []
            for source in SOURCES:
                flags = candidate_flags if source == "candidate.c" else COMPILE_FLAGS
                target = build / f"{Path(source).stem}.o"
                run_command([compiler, *flags, "-c", str(build / source), "-o", str(target)],
                            remaining(), stage)
                objects.append(str(target))
            executable = build / "matmul"
            run_command([compiler, *objects, "-lm", "-o", str(executable)], remaining(), stage)
            stage = "benchmark"
            stdout = run_command(
                [str(executable), str(workload.size), str(workload.seed), str(workload.warmups),
                 str(workload.repeats), role],
                remaining(),
                stage,
            )
            stage = "output"
            rows = list(csv.reader(stdout.splitlines(), strict=True))
            if len(rows) != workload.repeats:
                raise ValueError("benchmark returned an unexpected number of measurements")
            measurements = []
            for index, row in enumerate(rows, start=1):
                if len(row) != 4 or row[:3] != [str(index), "1", role]:
                    raise ValueError("benchmark returned an unexpected measurement sequence")
                if not row[3].isascii() or not row[3].isdigit():
                    raise ValueError("benchmark returned an invalid runtime")
                measurements.append(Measurement(index, 1, int(row[3])))
    except CommandError as exc:
        if exc.returncode is None:
            status = TrialStatus.TIMEOUT
        elif stage == "build":
            status = TrialStatus.BUILD_ERROR
        else:
            status = {20: TrialStatus.INCORRECT, 21: TrialStatus.RESOURCE_LIMIT}.get(
                exc.returncode, TrialStatus.CRASH
            )
        return TrialOutcome(candidate, workload, status, stage, environment, diagnostic=str(exc)[:2048])
    except (OSError, ValueError, csv.Error) as exc:
        status = {
            "build": TrialStatus.BUILD_ERROR,
            "benchmark": TrialStatus.CRASH,
            "output": TrialStatus.INVALID_OUTPUT,
        }[stage]
        return TrialOutcome(candidate, workload, status, stage, environment, diagnostic=str(exc)[:2048])
    return TrialOutcome(candidate, workload, TrialStatus.VALID, "complete", environment, tuple(measurements))
