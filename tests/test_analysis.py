from collections import defaultdict
from pathlib import Path
import unittest

from evolve.analysis import RANDOM_SEEDS, configuration_summaries, matched_effects, replay_convergence
from evolve.snapshot import read_snapshot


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
