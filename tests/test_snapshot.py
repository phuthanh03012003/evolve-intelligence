from contextlib import closing, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from evolve import cli, snapshot
from evolve.config import CandidateConfig, ExperimentSpec
from evolve.domain import Budget, Measurement, WorkloadSpec
from evolve.runner import TrialOutcome, TrialStatus
from evolve.search import run_session
from evolve.snapshot import export_snapshot, read_snapshot
from evolve.store import open_store


class SnapshotTests(unittest.TestCase):
    def test_collect_reports_no_trials_and_persists_deadline_sessions(self):
        def expire(spec, budget, **kwargs):
            ticks = iter((0, budget.max_wall_s))
            return run_session(spec, budget, clock=lambda: next(ticks, budget.max_wall_s), **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.collect_arguments(root)
            errors, output = StringIO(), StringIO()
            with (patch.object(snapshot, "run_session", expire),
                  redirect_stderr(errors), redirect_stdout(output)):
                self.assertEqual(cli.main(args), 1)
            self.assertIn("no trials were attempted", errors.getvalue())
            self.assertEqual(output.getvalue(), "")
            self.assertFalse((root / "snapshot").exists())
            with open_store(root / "history.db", read_only=True) as store:
                self.assertEqual(len(store.session_ids()), 2)
                for session_id in store.session_ids():
                    session = store.load(session_id)
                    self.assertEqual(session["stop_reason"], "deadline")
                    self.assertEqual(session["selection"], [])

    def test_collect_publishes_partial_coverage_for_each_session(self):
        def measure_one(spec, budget, **kwargs):
            elapsed = 0

            def evaluate(workload, candidate, **kwargs):
                nonlocal elapsed
                elapsed = budget.max_wall_s
                return TrialOutcome(candidate, workload, TrialStatus.TIMEOUT, "benchmark", {})

            return run_session(spec, budget, clock=lambda: elapsed, evaluate=evaluate, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self.collect_arguments(root)
            output = StringIO()
            with patch.object(snapshot, "run_session", measure_one), redirect_stdout(output):
                self.assertEqual(cli.main(args), 0)
            manifest, trials, measurements = read_snapshot(root / "snapshot")
            coverage = json.loads(output.getvalue())["coverage"]
            self.assertEqual(coverage, manifest["coverage"])
            self.assertEqual(coverage["status"], "partial")
            self.assertEqual(coverage["planned_evaluations"], 4)
            self.assertEqual(coverage["attempted_evaluations"], 2)
            self.assertEqual(coverage["rankable_evaluations"], 0)
            self.assertEqual({item["size"] for item in coverage["sessions"].values()}, {64, 128})
            self.assertTrue(all(item["stop_reason"] == "deadline"
                                for item in coverage["sessions"].values()))
            self.assertEqual([row["status"] for row in trials], ["TIMEOUT", "TIMEOUT"])
            self.assertEqual(measurements, [])

    def test_export_rejects_a_foreign_database_without_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db = root / "foreign.db"
            with closing(sqlite3.connect(db)) as connection:
                connection.execute("CREATE TABLE notes (message TEXT)")
            before = db.read_bytes()
            errors = StringIO()
            with redirect_stderr(errors):
                self.assertEqual(cli.main(["export", "--db", str(db),
                                           "--out", str(root / "snapshot")]), 1)
            self.assertIn("Evolve database schema", errors.getvalue())
            self.assertEqual(db.read_bytes(), before)
            self.assertFalse((root / "snapshot").exists())

    def collect_arguments(self, root):
        spec = root / "spec.json"
        spec.write_text(json.dumps({
            "workload": {"repeats": 1},
            "search_space": {"loop_orders": ["ijk", "ikj"]},
        }))
        return ["collect", "--spec", str(spec), "--sizes", "64", "128", "--seeds", "42",
                "--db", str(root / "history.db"), "--out", str(root / "snapshot")]

    def test_export_has_joinable_repetitions_and_keeps_failures(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            snapshot = root / "snapshot"

            def evaluate(workload, candidate, **kwargs):
                environment = {"machine": "test", "source_sha256": "source"}
                if candidate.loop_order == "ijk":
                    return TrialOutcome(candidate, workload, TrialStatus.BUILD_ERROR, "build",
                                        environment, diagnostic="compiler failed")
                return TrialOutcome(candidate, workload, TrialStatus.VALID, "complete",
                                    environment, (Measurement(1, 1, 17),))

            with open_store(root / "history.db") as store:
                for size, seed in ((64, 7), (128, 9)):
                    spec = ExperimentSpec(WorkloadSpec(size=size, seed=seed, repeats=1),
                                          (CandidateConfig("ijk"), CandidateConfig("ikj")))
                    store.save(run_session(spec, Budget(2), planner_name="exhaustive",
                                           evaluate=evaluate))
                manifest = export_snapshot(store, store.session_ids(), snapshot)
            read_back, trials, samples = read_snapshot(snapshot)
            self.assertEqual(manifest, read_back)
            self.assertEqual({(row["size"], row["input_seed"]) for row in trials},
                             {("64", "7"), ("128", "9")})
            self.assertEqual(len(samples), 2)
            measured = {row["trial_id"] for row in samples}
            self.assertEqual(measured, {row["trial_id"] for row in trials if row["status"] == "VALID"})
            self.assertTrue(all(row["objective_ns"] == "" for row in trials
                                if row["status"] == "BUILD_ERROR"))
            self.assertTrue(all(row["environment_id"] in manifest["environments"] for row in trials))
            with (snapshot / "measurements.csv").open("a") as stream:
                stream.write("tampered\n")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                read_snapshot(snapshot)
