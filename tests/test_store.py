import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from evolve.config import CandidateConfig, ExperimentSpec
from evolve.domain import Budget, Measurement, WorkloadSpec
from evolve.runner import TrialOutcome, TrialStatus
from evolve.search import run_session
from evolve.store import open_store


class StorageTests(unittest.TestCase):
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
