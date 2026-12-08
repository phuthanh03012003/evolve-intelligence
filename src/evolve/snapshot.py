"""Collect a workload grid and export verifiable, joinable benchmark data."""

from contextlib import contextmanager
import csv
from dataclasses import replace
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import tempfile

from .config import ExperimentSpec
from .domain import Budget
from .provenance import SCHEMA_VERSION, environment_fields, stable_id
from .search import run_session
from .store import Store

TRIAL_FIELDS = (
    "trial_id", "session_id", "phase", "position", "workload_id", "environment_id", "config_id",
    "size", "input_seed", "loop_order", "tile_size", "optimization", "status", "stage",
    "diagnostic", "objective_ns", "samples", "median_ns", "min_ns", "max_ns", "iqr_ns",
    "below_resolution", "source_sha256", "reference_flags", "candidate_flags", "started_at",
    "finished_at",
)
MEASUREMENT_FIELDS = ("trial_id", "repetition", "order", "runtime_ns")


def collect_grid(store: Store, spec: ExperimentSpec, sizes, seeds, *, cc: str, timeout: float):
    workloads = tuple(replace(spec.workload, size=size, seed=seed)
                      for size, seed in product(sorted(set(sizes)), sorted(set(seeds))))
    budget = Budget(len(spec.candidates), timeout)
    session_ids = []
    for workload in workloads:
        session = run_session(replace(spec, workload=workload), budget,
                              planner_name="exhaustive", cc=cc)
        store.save(session)
        session_ids.append(session.session_id)
    return tuple(session_ids)


def _write_table(path: Path, fields, rows) -> dict:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return {"rows": len(rows), "sha256": sha256(path.read_bytes()).hexdigest()}


@contextmanager
def new_directory(destination: Path):
    """Publish a complete directory only after all files have been written."""
    if destination.exists() or destination.is_symlink():
        raise ValueError(f"output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage within the destination filesystem for an atomic directory rename.
    with tempfile.TemporaryDirectory(prefix=".evolve-", dir=destination.parent) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        yield stage
        if destination.exists() or destination.is_symlink():
            raise ValueError(f"output directory already exists: {destination}")
        stage.rename(destination)


def export_snapshot(store: Store, session_ids, destination: Path) -> dict:
    sessions = {}
    environments = {}
    trial_rows = []
    measurements = []
    session_coverage = {}
    for session_id in dict.fromkeys(session_ids):
        session = store.load(session_id)
        selection, baseline, confirmation = (session.pop(key)
                                              for key in ("selection", "baseline", "confirmation"))
        sessions[session_id] = session
        workload = session["spec"]["workload"]
        session_coverage[session_id] = {
            "size": workload["size"],
            "input_seed": workload["seed"],
            "planned_evaluations": len(session["spec"]["candidates"]),
            "attempted_evaluations": len(selection),
            "rankable_evaluations": sum(trial["objective_ns"] is not None for trial in selection),
            "stop_reason": session["stop_reason"],
        }
        for trial in [baseline, *selection, *confirmation]:
            if trial is None:
                continue
            environment = trial["environment"]
            environments[trial["environment_id"]] = environment_fields(environment)
            fields = {field: trial[field] for field in TRIAL_FIELDS if field in trial}
            trial_rows.append({
                **fields,
                **trial["summary"],
                **trial["candidate"],
                "size": trial["workload"]["size"],
                "input_seed": trial["workload"]["seed"],
                **{field: environment.get(field) for field in (
                    "source_sha256", "reference_flags", "candidate_flags")},
            })
            measurements.extend(dict(trial_id=trial["trial_id"], **sample)
                                for sample in trial["measurements"])
    if not sessions:
        raise ValueError("a snapshot requires at least one session")
    if not trial_rows:
        raise ValueError("no trials were attempted; no snapshot was published")

    planned = sum(item["planned_evaluations"] for item in session_coverage.values())
    attempted = sum(item["attempted_evaluations"] for item in session_coverage.values())
    coverage = {
        "status": "complete" if attempted == planned else "partial",
        "planned_evaluations": planned,
        "attempted_evaluations": attempted,
        "rankable_evaluations": sum(item["rankable_evaluations"]
                                    for item in session_coverage.values()),
        "sessions": session_coverage,
    }

    with new_directory(destination) as stage:
        files = {
            "trials.csv": _write_table(stage / "trials.csv", TRIAL_FIELDS, trial_rows),
            "measurements.csv": _write_table(stage / "measurements.csv", MEASUREMENT_FIELDS,
                                             measurements),
        }
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "protocol_versions": sorted({session["protocol"]["version"] for session in sessions.values()}),
            "session_ids": list(sessions),
            "sessions": sessions,
            "environments": environments,
            "coverage": coverage,
            "files": files,
        }
        manifest["snapshot_id"] = stable_id(manifest)
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                            encoding="utf-8")
    return manifest


def read_snapshot(directory: Path) -> tuple[dict, list[dict], list[dict]]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    expected_id = manifest.pop("snapshot_id")
    if manifest["schema_version"] != SCHEMA_VERSION or stable_id(manifest) != expected_id:
        raise ValueError("invalid snapshot manifest or unsupported schema version")
    manifest["snapshot_id"] = expected_id
    tables = []
    for filename, fields in (("trials.csv", TRIAL_FIELDS), ("measurements.csv", MEASUREMENT_FIELDS)):
        path = directory / filename
        descriptor = manifest["files"][filename]
        if sha256(path.read_bytes()).hexdigest() != descriptor["sha256"]:
            raise ValueError(f"snapshot checksum mismatch: {filename}")
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            if tuple(reader.fieldnames or ()) != fields or len(rows) != descriptor["rows"]:
                raise ValueError(f"snapshot schema or row count mismatch: {filename}")
        tables.append(rows)
    trials, samples = tables
    trial_ids = {row["trial_id"] for row in trials}
    if len(trial_ids) != len(trials) or any(
        row["session_id"] not in manifest["sessions"]
        or row["environment_id"] not in manifest["environments"] for row in trials
    ) or any(row["trial_id"] not in trial_ids for row in samples):
        raise ValueError("snapshot contains duplicate IDs or missing provenance")
    return manifest, trials, samples
