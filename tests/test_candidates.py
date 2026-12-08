import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from evolve import runner
from evolve.config import CandidateConfig, ExperimentSpec, LOOP_ORDERS, OPTIMIZATIONS
from evolve.domain import WorkloadSpec


class ConfigTests(unittest.TestCase):
    def test_equivalent_specs_have_stable_order_and_ids_across_processes(self):
        first = {"workload": {"size": 9}, "search_space": {
            "loop_orders": ["ikj", "ijk"], "tile_sizes": [8, None],
            "optimizations": ["-O3", "-O0"]}}
        second = {"search_space": {
            "optimizations": ["-O0", "-O3"], "tile_sizes": [None, 8, 8],
            "loop_orders": ["ijk", "ikj", "ijk"]}, "workload": {"seed": 19, "size": 9}}
        command = [sys.executable, "-c", """
import json, sys
from evolve.config import ExperimentSpec
print([candidate.config_id for candidate in
       ExperimentSpec.from_document(json.loads(sys.argv[1])).candidates])
"""]
        self.assertEqual(*(subprocess.check_output([*command, json.dumps(spec)])
                           for spec in (first, second)))
        candidates = ExperimentSpec.from_document(first).candidates
        self.assertEqual(len({candidate.config_id for candidate in candidates}), 6)

    def test_invalid_fields(self):
        for space, field in (({"tile_sizes": [True]}, "tile_sizes"),
                             ({"loop_orders": ["ijk"], "tile_sizes": [4]}, "tile_sizes"),
                             ({"optimizations": ["-Ofast"]}, "optimizations"),
                             ({"loop_orders": ["abc"]}, "loop_orders")):
            with self.subTest(space=space), self.assertRaisesRegex(ValueError, field):
                ExperimentSpec.from_document({"workload": {}, "search_space": space})


class OutcomeTests(unittest.TestCase):
    def test_failures_are_distinct_and_unrankable(self):
        cases = (
            ("build", 1, runner.TrialStatus.BUILD_ERROR),
            ("benchmark", None, runner.TrialStatus.TIMEOUT),
            ("benchmark", -11, runner.TrialStatus.CRASH),
            ("benchmark", 20, runner.TrialStatus.INCORRECT),
            ("benchmark", 21, runner.TrialStatus.RESOURCE_LIMIT),
            ("benchmark", 0, runner.TrialStatus.INVALID_OUTPUT),
        )
        for failure_stage, code, status in cases:
            def simulate(command, timeout, stage):
                if stage == failure_stage:
                    if code == 0:
                        return "junk"
                    raise runner.CommandError(stage, "diagnostic " * 300, code)
                return "compiler\n"

            with self.subTest(status=status), patch.object(runner, "run_command", simulate):
                result = runner.run_candidate(WorkloadSpec(), CandidateConfig("ikj"))
                self.assertEqual(result.status, status)
                self.assertIsNone(result.objective_ns)
                self.assertEqual(result.measurements, ())
                self.assertLessEqual(len(result.diagnostic), 2048)
                self.assertEqual(len(result.environment["source_sha256"]), 64)


@unittest.skipUnless(shutil.which("cc"), "requires a C compiler")
class CandidateIntegrationTests(unittest.TestCase):
    def test_all_untiled_orders_and_optimization_levels(self):
        workload = WorkloadSpec(size=7, seed=19, warmups=0, repeats=1)
        for order in LOOP_ORDERS:
            for optimization in OPTIMIZATIONS:
                candidate = CandidateConfig(order, optimization=optimization)
                with self.subTest(candidate=candidate):
                    result = runner.run_candidate(workload, candidate)
                    self.assertEqual(result.status, runner.TrialStatus.VALID, result.diagnostic)
                    self.assertEqual(result.candidate.config_id, candidate.config_id)
                    self.assertEqual(len(result.measurements), 1)
                    self.assertEqual(result.environment["reference_flags"], " ".join(runner.COMPILE_FLAGS))
                    self.assertIn(optimization, result.environment["candidate_flags"].split())

    def test_tile_boundaries_and_single_baseline(self):
        for optimization in OPTIMIZATIONS:
            for size, seed in ((8, 0), (7, 23), (3, 42)):
                with self.subTest(optimization=optimization, size=size):
                    result = runner.run_candidate(
                        WorkloadSpec(size=size, seed=seed, repeats=2, warmups=1),
                        CandidateConfig("ikj", 4, optimization))
                    self.assertEqual(result.status, runner.TrialStatus.VALID, result.diagnostic)
                    self.assertEqual(len(result.measurements), 2)
        baseline = runner.run_baseline(WorkloadSpec(size=7, repeats=2))
        self.assertEqual(baseline.status, runner.TrialStatus.VALID)
        self.assertEqual(len(baseline.measurements), 2)

    def test_single_run_rejects_wrong_candidate(self):
        with tempfile.TemporaryDirectory() as directory:
            sources = Path(directory)
            shutil.copytree(runner.KERNEL_DIR, sources, dirs_exist_ok=True)
            candidate = sources / "candidate.c"
            candidate.write_text(candidate.read_text().replace(
                "double factor = a[i * n + k];", "double factor = 2.0 * a[i * n + k];"))
            with patch.object(runner, "KERNEL_DIR", sources):
                result = runner.run_candidate(WorkloadSpec(size=3), CandidateConfig("ikj"))
        self.assertEqual(result.status, runner.TrialStatus.INCORRECT, result.diagnostic)
        self.assertIsNone(result.objective_ns)
