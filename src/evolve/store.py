"""SQLite persistence for completed and budget-interrupted search sessions."""

from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3

from .config import canonical_json
from .provenance import SCHEMA_VERSION, environment_fields, stable_id
from .search import SearchSession

SCHEMA = """
CREATE TABLE workloads (
    id TEXT PRIMARY KEY, settings TEXT NOT NULL
);
CREATE TABLE candidates (
    id TEXT PRIMARY KEY, settings TEXT NOT NULL
);
CREATE TABLE environments (
    id TEXT PRIMARY KEY, settings TEXT NOT NULL
);
CREATE TABLE sessions (
    id TEXT PRIMARY KEY,
    workload_id TEXT NOT NULL REFERENCES workloads(id),
    started_at TEXT NOT NULL,
    manifest TEXT NOT NULL
);
CREATE TABLE trials (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    candidate_id TEXT NOT NULL REFERENCES candidates(id),
    environment_id TEXT NOT NULL REFERENCES environments(id),
    phase TEXT NOT NULL CHECK (phase IN ('selection', 'baseline', 'confirmation')),
    position INTEGER NOT NULL CHECK (position > 0),
    status TEXT NOT NULL,
    details TEXT NOT NULL,
    UNIQUE (session_id, phase, position)
);
CREATE TABLE measurements (
    trial_id TEXT NOT NULL REFERENCES trials(id),
    repetition INTEGER NOT NULL CHECK (repetition > 0),
    run_order INTEGER NOT NULL CHECK (run_order > 0),
    runtime_ns INTEGER NOT NULL CHECK (runtime_ns >= 0),
    PRIMARY KEY (trial_id, repetition)
);
"""

_TABLE_DEFINITIONS = tuple(statement.strip() for statement in SCHEMA.split(";") if statement.strip())
_EXPECTED_TABLES = {statement.split()[2]: " ".join(statement.split())
                    for statement in _TABLE_DEFINITIONS}


def _validate_schema(connection: sqlite3.Connection, *, initialize: bool = False) -> None:
    version = connection.execute("PRAGMA user_version").fetchone()[0]
    if version == 0 and initialize:
        has_schema = connection.execute("SELECT 1 FROM sqlite_schema LIMIT 1").fetchone()
        application_id = connection.execute("PRAGMA application_id").fetchone()[0]
        if has_schema or application_id:
            raise ValueError("unrecognized Evolve database schema")
        for statement in _TABLE_DEFINITIONS:
            connection.execute(statement)
        connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        return
    if version != SCHEMA_VERSION:
        raise ValueError(f"unsupported Evolve database schema version: {version}")
    actual = dict(connection.execute("SELECT name, sql FROM sqlite_schema WHERE type = 'table'"))
    if any(" ".join(actual.get(name, "").split()) != expected
           for name, expected in _EXPECTED_TABLES.items()):
        raise ValueError("unrecognized Evolve database schema")


@contextmanager
def open_store(path: Path, *, read_only: bool = False):
    if read_only:
        connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path)
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        if read_only:
            _validate_schema(connection)
        else:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                _validate_schema(connection, initialize=True)
        yield Store(connection)
    finally:
        connection.close()


class Store:
    def __init__(self, connection: sqlite3.Connection):
        self.connection = connection

    def save(self, session: SearchSession) -> None:
        document = session.to_document()
        baseline = document.pop("baseline")
        trials = document.pop("selection") + document.pop("confirmation")
        if baseline is not None:
            trials.append(baseline)
        workload = document["spec"]["workload"]
        workload_id = stable_id(workload)
        with self.connection:
            self.connection.execute("INSERT OR IGNORE INTO workloads VALUES (?, ?)",
                                    (workload_id, canonical_json(workload)))
            self.connection.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                                    (session.session_id, workload_id, session.started_at,
                                     canonical_json(document)))
            for trial in trials:
                self._write_trial(trial)

    def _write_trial(self, trial):
        candidate = trial.pop("candidate")
        trial.pop("workload")
        environment = trial.pop("environment")
        samples = trial.pop("measurements")
        self.connection.execute("INSERT OR IGNORE INTO candidates VALUES (?, ?)",
                                (trial["config_id"], canonical_json(candidate)))
        host = environment_fields(environment)
        self.connection.execute("INSERT OR IGNORE INTO environments VALUES (?, ?)",
                                (trial["environment_id"], canonical_json(host)))
        trial["build"] = {key: value for key, value in environment.items() if key not in host}
        self.connection.execute(
            "INSERT INTO trials VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (trial["trial_id"], trial["session_id"], trial["config_id"], trial["environment_id"],
             trial["phase"], trial["position"], trial["status"], canonical_json(trial)),
        )
        self.connection.executemany(
            "INSERT INTO measurements VALUES (?, ?, ?, ?)",
            ((trial["trial_id"], sample["repetition"], sample["order"], sample["runtime_ns"])
             for sample in samples),
        )

    def session_ids(self) -> tuple[str, ...]:
        return tuple(row[0] for row in self.connection.execute(
            "SELECT id FROM sessions ORDER BY started_at, id"))

    def load(self, session_id: str) -> dict:
        row = self.connection.execute(
            """SELECT s.manifest, w.settings FROM sessions s
               JOIN workloads w ON w.id = s.workload_id WHERE s.id = ?""",
            (session_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"session not found: {session_id}")
        document, workload = map(json.loads, row)
        document.update(selection=[], baseline=None, confirmation=[])
        trials = self.connection.execute(
            """SELECT t.details, c.settings, e.settings FROM trials t
               JOIN candidates c ON c.id = t.candidate_id
               JOIN environments e ON e.id = t.environment_id
               WHERE t.session_id = ? ORDER BY t.phase, t.position""",
            (session_id,),
        )
        for row in trials:
            trial, candidate, environment = map(json.loads, row)
            trial.update(candidate=candidate, workload=workload,
                         environment={**environment, **trial.pop("build")},
                         measurements=self._measurements(trial["trial_id"]))
            if trial["phase"] == "baseline":
                document["baseline"] = trial
            else:
                document[trial["phase"]].append(trial)
        return document

    def _measurements(self, trial_id: str) -> list[dict]:
        rows = self.connection.execute(
            """SELECT repetition, run_order, runtime_ns FROM measurements
               WHERE trial_id = ? ORDER BY repetition""", (trial_id,))
        return [dict(repetition=repetition, order=order, runtime_ns=runtime)
                for repetition, order, runtime in rows]
