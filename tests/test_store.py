from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from evolve import cli
from evolve.config import CandidateConfig, ExperimentSpec
from evolve.domain import Budget, Measurement, WorkloadSpec
from evolve.runner import TrialOutcome, TrialStatus
from evolve.search import run_session
from evolve.store import SCHEMA, open_store


class StorageTests(unittest.TestCase):
    def test_history_rejects_foreign_databases_without_modifying_them(self):
        for version in (0, 1):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "unrelated.db"
                with closing(sqlite3.connect(path)) as connection, connection:
                    connection.execute("CREATE TABLE notes (message TEXT NOT NULL)")
                    connection.execute("INSERT INTO notes VALUES ('keep this')")
                    connection.execute(f"PRAGMA user_version = {version}")
                before = path.read_bytes()
                errors, output = StringIO(), StringIO()
                with redirect_stderr(errors), redirect_stdout(output):
                    self.assertEqual(cli.main(["history", "--db", str(path)]), 1)
                self.assertIn("Evolve database schema", errors.getvalue())
                self.assertEqual(output.getvalue(), "")
                with self.assertRaisesRegex(ValueError, "unrecognized Evolve database schema"):
                    with open_store(path):
                        self.fail("a foreign database must not be opened for writing")
                self.assertEqual(path.read_bytes(), before)
                with closing(sqlite3.connect(path)) as connection:
                    self.assertEqual(connection.execute("PRAGMA user_version").fetchone(), (version,))
                    self.assertEqual(connection.execute("SELECT * FROM notes").fetchall(),
                                     [("keep this",)])

    def test_read_only_opens_original_schema_and_rejects_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history ?#.db"
            with closing(sqlite3.connect(path)) as connection:
                connection.executescript(SCHEMA.replace("CREATE TABLE", "CREATE TABLE IF NOT EXISTS")
                                         + "PRAGMA user_version = 1;")
            with open_store(path) as store:
                session = self.session()
                store.save(session)
            with open_store(path, read_only=True) as store:
                self.assertEqual(store.session_ids(), (session.session_id,))
                self.assertEqual(store.load(session.session_id)["session_id"], session.session_id)
                with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                    store.connection.execute("DELETE FROM sessions")
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(cli.main(["history", "--db", str(path)]), 0)
            self.assertEqual(json.loads(output.getvalue())["session_ids"], [session.session_id])

    def session(self):
        spec = ExperimentSpec(WorkloadSpec(size=9, seed=7, repeats=2),
                              tuple(CandidateConfig(order) for order in ("ijk", "ikj", "kij")))

        def evaluate(workload, candidate, **kwargs):
            env = {"machine": "test", "compiler": "cc",
                   "source_sha256": "example", "reference_flags": "-O3"}
            if candidate.loop_order == "ikj":
                return TrialOutcome(candidate, workload, TrialStatus.BUILD_ERROR, "build", env,
                                    diagnostic="test build failure")
            return TrialOutcome(candidate, workload, TrialStatus.VALID, "complete", env,
                                (Measurement(1, 1, 13), Measurement(2, 1, 17)))

        return run_session(spec, Budget(2), planner_name="exhaustive", planner_seed=37,
                           confirm=1, evaluate=evaluate)

    def test_reopen_preserves_trials_measurements_and_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.db"
            session = self.session()
            expected = json.loads(json.dumps(session.to_document()))
            with open_store(path) as store:
                store.save(session)
            with open_store(path) as store:
                self.assertEqual(store.session_ids(), (session.session_id,))
                result = store.load(session.session_id)
                self.assertEqual(result, expected)
                self.assertEqual(result["planner_seed"], 37)
                self.assertEqual(result["selection"][0]["workload"]["seed"], 7)
                self.assertEqual(result["selection"][1]["status"], "BUILD_ERROR")
                self.assertEqual(result["selection"][1]["measurements"], [])
                self.assertIsNone(result["selection"][1]["objective_ns"])
                self.assertEqual(result["selection"][1]["environment"]["source_sha256"], "example")
                self.assertEqual(store.connection.execute("PRAGMA foreign_key_check").fetchall(), [])
                with self.assertRaises(sqlite3.IntegrityError):
                    store.connection.execute("INSERT INTO measurements VALUES ('missing', 1, 1, 1)")

    def test_write_failure_rolls_back_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "history.db"
            with open_store(path) as store:
                store.connection.executescript("""
                    CREATE TRIGGER fail_sample BEFORE INSERT ON measurements
                    WHEN NEW.repetition = 2 BEGIN
                        SELECT RAISE(ABORT, 'simulated failure');
                    END;
                """)
                with self.assertRaisesRegex(sqlite3.IntegrityError, "simulated failure"):
                    store.save(self.session())
                for table in ("workloads", "environments", "candidates", "sessions",
                              "trials", "measurements"):
                    self.assertEqual(store.connection.execute(f"SELECT count(*) FROM {table}")
                                     .fetchone()[0], 0)
