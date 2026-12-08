from pathlib import Path
import tempfile
import unittest

from evolve.config import CandidateConfig, ExperimentSpec
from evolve.domain import Budget, Measurement, WorkloadSpec
from evolve.runner import TrialOutcome, TrialStatus
from evolve.search import run_session
from evolve.snapshot import export_snapshot, read_snapshot
from evolve.store import open_store


class SnapshotTests(unittest.TestCase):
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
