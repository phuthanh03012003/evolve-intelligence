"""Build and run the first reproducible matmul comparison."""

import argparse
import csv
import hashlib
import math
import os
import platform
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
import tempfile


KERNEL_DIR = Path(__file__).with_name("kernels")
SOURCES = ("benchmark.c", "reference.c", "candidate.c")
VARIANTS = ("reference_ijk", "candidate_ikj")
COMPILE_FLAGS = ("-std=c11", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror")
MEASUREMENT_FIELDS = ("repetition", "order", "variant", "runtime_ns")


def bounded_int(minimum: int, maximum: int):
    def parse(value: str) -> int:
        result = int(value)
        if not minimum <= result <= maximum:
            raise argparse.ArgumentTypeError(f"expected a value from {minimum} to {maximum}")
        return result

    return parse


def run_command(command: list[str], timeout: float, stage: str) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f"{stage} timed out after {timeout:g} seconds") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit status {result.returncode}"
        raise ValueError(f"{stage} failed: {detail}")
    return result.stdout


def parse_measurements(stdout: str, repeats: int, warmups: int) -> list[dict]:
    rows = list(csv.reader(stdout.splitlines()))
    if len(rows) != repeats * 2:
        raise ValueError("benchmark returned an unexpected number of measurements")

    measurements = []
    for index, row in enumerate(rows):
        repetition, order = divmod(index, 2)
        expected_variant = VARIANTS[(repetition + order + warmups) % 2]
        if len(row) != 4 or row[:3] != [str(repetition + 1), str(order + 1), expected_variant]:
            raise ValueError("benchmark returned an unexpected measurement sequence")
        if not row[3].isascii() or not row[3].isdigit():
            raise ValueError("benchmark returned an invalid runtime")
        measurements.append(dict(zip(MEASUREMENT_FIELDS, row, strict=True)))
    return measurements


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


def write_csv(path: Path, metadata: dict, measurements: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path.parent, delete=False
        ) as stream:
            temporary_path = Path(stream.name)
            writer = csv.DictWriter(stream, [*metadata, *MEASUREMENT_FIELDS])
            writer.writeheader()
            for row in measurements:
                writer.writerow({**metadata, **row})
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def benchmark(args: argparse.Namespace) -> None:
    compiler = shutil.which(args.cc)
    if compiler is None:
        raise ValueError(f"C compiler not found: {args.cc}")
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
            [str(executable), str(args.size), str(args.seed), str(args.warmups), str(args.repeats)],
            args.timeout,
            "benchmark",
        )

    measurements = parse_measurements(stdout, args.repeats, args.warmups)
    metadata = {
        "size": args.size,
        "seed": args.seed,
        "warmups_per_variant": args.warmups,
        "repeats_per_variant": args.repeats,
        "status": "VALID",
        "cpu": cpu_model(),
        "machine": platform.machine(),
        "os": platform.platform(),
        "compiler": compiler,
        "compiler_version": compiler_version,
        "compiler_flags": " ".join(COMPILE_FLAGS),
        "source_sha256": source_hash.hexdigest(),
    }
    write_csv(args.out, metadata, measurements)
    medians = {
        variant: median(int(row["runtime_ns"]) for row in measurements if row["variant"] == variant)
        for variant in VARIANTS
    }
    for variant, duration in medians.items():
        result = f"{duration / 1_000_000:.6f} ms" if duration else "below timer resolution"
        print(f"{variant}: {result} median (VALID)")
    if all(medians.values()):
        ratio = medians["reference_ijk"] / medians["candidate_ikj"]
        print(f"Reference/candidate runtime ratio: {ratio:.3f}x")
    print(f"Wrote {len(measurements)} timings to {args.out}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="evolve")
    commands = parser.add_subparsers(dest="command", required=True)
    matmul = commands.add_parser("benchmark", help="compare two CPU matmul kernels")
    matmul.add_argument("--size", type=bounded_int(1, 2048), default=256)
    matmul.add_argument("--seed", type=bounded_int(0, 2**32 - 1), default=42)
    matmul.add_argument("--warmups", type=bounded_int(0, 100), default=2)
    matmul.add_argument("--repeats", type=bounded_int(1, 100), default=7)
    matmul.add_argument("--cc", default="cc", help="C compiler executable")
    matmul.add_argument("--timeout", type=float, default=30, help="benchmark timeout in seconds")
    matmul.add_argument("--out", type=Path, default=Path("artifacts/matmul.csv"))
    args = parser.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be a finite positive number")
    try:
        benchmark(args)
    except (OSError, ValueError) as exc:
        print(f"evolve: {exc}", file=sys.stderr)
        return 1
    return 0
