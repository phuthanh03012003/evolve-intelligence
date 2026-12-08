from collections import defaultdict
from pathlib import Path
import shutil
import tempfile
import unittest

from evolve.analysis import (
    RANDOM_SEEDS, configuration_summaries, matched_effects, replay_convergence, write_report,
)
from evolve.config import CandidateConfig, ExperimentSpec
from evolve.domain import Budget, WorkloadSpec
from evolve.search import run_session
from evolve.snapshot import export_snapshot, read_snapshot
from evolve.store import open_store


class AnalysisTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        snapshot = Path(__file__).resolve().parents[1] / "reports" / "phase1-snapshot"
        cls.manifest, cls.trials, cls.raw = read_snapshot(snapshot)

    def test_summaries_account_for_every_trial_and_sample(self):
        summaries = configuration_summaries(self.trials)
        self.assertEqual(sum(row["trials"] for row in summaries), len(self.trials))
        self.assertEqual(sum(row["samples"] for row in summaries), len(self.raw))
        self.assertEqual({row["input_seed"] for row in summaries}, {"42", "123"})
        effects = matched_effects(self.trials)
        self.assertEqual({row["feature"] for row in effects}, {"loop order", "tile size", "optimization"})
        self.assertTrue(all(row["median_speedup"] > 0 for row in effects))

    @unittest.skipUnless(shutil.which("cc"), "requires a C compiler")
    def test_mixed_warmup_and_repeat_counts_keep_distinct_workloads(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with open_store(root / "history.db") as store:
                for warmups, repeats in ((0, 3), (2, 7)):
                    workload = WorkloadSpec(size=64, seed=42, warmups=warmups, repeats=repeats)
                    spec = ExperimentSpec(workload, (CandidateConfig("ikj"),))
                    store.save(run_session(spec, Budget(1), planner_name="exhaustive"))
                export_snapshot(store, store.session_ids(), root / "snapshot")

            manifest, trials, raw = read_snapshot(root / "snapshot")
            summary = configuration_summaries(trials)
            self.assertEqual(len({row["config_id"] for row in trials}), 1)
            self.assertEqual(len({row["environment_id"] for row in trials}), 1)
            self.assertEqual({row["workload_id"]: row["samples"] for row in summary},
                             {row["workload_id"]: int(row["samples"]) for row in trials})
            self.assertEqual(sorted(row["samples"] for row in summary), [3, 7])
            self.assertTrue(all(row["trials"] == 1 for row in summary))
            write_report(root, manifest, trials, raw, summary, [], [])
            report = (root / "report.md").read_text()
            self.assertIn("| 64 / 42 | 0 / 3 | 1 | 3 |", report)
            self.assertIn("| 64 / 42 | 2 / 7 | 1 | 7 |", report)

    def test_exhaustive_replay_reaches_observed_best_and_random_records_seeds(self):
        traces = defaultdict(list)
        for row in replay_convergence(self.manifest, self.trials):
            traces[row["session_id"], row["planner"], row["planner_seed"]].append(row)
        self.assertEqual({key[2] for key in traces if key[1] == "random"}, set(RANDOM_SEEDS))
        self.assertEqual(len(traces), len(self.manifest["session_ids"]) * (len(RANDOM_SEEDS) + 2))
        for rows in traces.values():
            self.assertEqual(len({row["config_id"] for row in rows}), len(rows))
            self.assertEqual(rows[-1]["pct_above_observed_best"], 0)
            measured = [row["best_so_far_ns"] for row in rows if row["best_so_far_ns"] is not None]
            self.assertEqual(measured, sorted(measured, reverse=True))
