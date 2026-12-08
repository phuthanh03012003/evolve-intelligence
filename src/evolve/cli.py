"""Build and run the first reproducible matmul comparison."""

import argparse
import csv
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

from . import runner
from .config import ExperimentSpec
from .domain import Budget, Candidate, TrialResult, WorkloadSpec
from .search import run_session
from .snapshot import collect_grid, export_snapshot
from .store import open_store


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
    optimize = commands.add_parser("optimize", help="search the candidates in a JSON spec")
    optimize.add_argument("--spec", required=True, type=Path)
    optimize.add_argument("--planner", choices=("random", "heuristic", "exhaustive"),
                          default="random")
    optimize.add_argument("--planner-seed", type=int, default=42)
    optimize.add_argument("--max-evaluations", type=int, default=10)
    optimize.add_argument("--timeout", type=float, default=Budget.max_wall_s)
    optimize.add_argument("--cc", default="cc")
    optimize.add_argument("--baseline", action="store_true")
    optimize.add_argument("--confirm", type=int, default=2)
    optimize.add_argument("--db", type=Path, help="save the complete session to SQLite")
    history = commands.add_parser("history", help="read sessions from a benchmark database")
    history.add_argument("--db", required=True, type=Path)
    history.add_argument("--session-id")
    collect = commands.add_parser("collect", help="measure and export a workload grid")
    collect.add_argument("--spec", required=True, type=Path)
    collect.add_argument("--sizes", required=True, type=int, nargs="+")
    collect.add_argument("--seeds", required=True, type=int, nargs="+")
    collect.add_argument("--timeout", type=float, default=Budget.max_wall_s)
    collect.add_argument("--cc", default="cc")
    collect.add_argument("--db", required=True, type=Path)
    collect.add_argument("--out", required=True, type=Path)
    export = commands.add_parser("export", help="snapshot sessions from SQLite")
    export.add_argument("--db", required=True, type=Path)
    export.add_argument("--session-id", action="append")
    export.add_argument("--out", required=True, type=Path)
    analysis = commands.add_parser("analyze", help="replay and plot a verified snapshot")
    analysis.add_argument("--snapshot", required=True, type=Path)
    analysis.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "analyze":
        from .analysis import analyze

        try:
            analyze(args.snapshot, args.out)
        except ModuleNotFoundError as exc:
            if exc.name != "matplotlib":
                raise
            print("evolve: install plotting dependencies with pip install '.[analysis]'",
                  file=sys.stderr)
            return 1
        except (OSError, ValueError) as exc:
            print(f"evolve: {exc}", file=sys.stderr)
            return 1
        print(f"Wrote analysis to {args.out}")
        return 0
    if args.command in {"collect", "export"}:
        try:
            if args.out.exists() or args.out.is_symlink():
                raise ValueError(f"output directory already exists: {args.out}")
            if args.command == "export" and not args.db.is_file():
                raise ValueError(f"database not found: {args.db}")
            with open_store(args.db, read_only=args.command == "export") as store:
                if args.command == "collect":
                    ids = collect_grid(store, ExperimentSpec.load(args.spec), args.sizes,
                                       args.seeds, cc=args.cc, timeout=args.timeout)
                else:
                    ids = args.session_id or store.session_ids()
                manifest = export_snapshot(store, ids, args.out)
            print(json.dumps({"snapshot_id": manifest["snapshot_id"],
                              "session_ids": manifest["session_ids"],
                              "coverage": manifest["coverage"]}, indent=2))
        except (OSError, ValueError, sqlite3.Error) as exc:
            print(f"evolve: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "history":
        try:
            if not args.db.is_file():
                raise ValueError(f"database not found: {args.db}")
            with open_store(args.db, read_only=True) as store:
                result = store.load(args.session_id) if args.session_id else {
                    "session_ids": store.session_ids()
                }
            print(json.dumps(result, indent=2))
        except (OSError, ValueError, sqlite3.Error) as exc:
            print(f"evolve: {exc}", file=sys.stderr)
            return 1
        return 0
    if args.command == "optimize":
        try:
            experiment = ExperimentSpec.load(args.spec)
            budget = Budget(args.max_evaluations, args.timeout)
            session = run_session(
                experiment, budget, planner_name=args.planner, planner_seed=args.planner_seed,
                cc=args.cc, baseline=args.baseline, confirm=args.confirm,
            )
            if args.db:
                with open_store(args.db) as store:
                    store.save(session)
            print(json.dumps(session.to_document(), indent=2))
        except (OSError, ValueError, sqlite3.Error) as exc:
            print(f"evolve: {exc}", file=sys.stderr)
            return 1
        return 0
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
