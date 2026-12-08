import csv
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from evolve import cli
from evolve.domain import Budget, Candidate, WorkloadSpec


class MeasurementTests(unittest.TestCase):
    def test_timer_resolution_can_produce_zero_elapsed_time(self):
        workload = WorkloadSpec(warmups=0, repeats=1)
        trials = cli.parse_trials("1,1,reference_ijk,0\n1,2,candidate_ikj,0\n", workload)
        self.assertEqual([trial.candidate for trial in trials],
                         [Candidate.REFERENCE_IJK, Candidate.CANDIDATE_IKJ])
        self.assertEqual([trial.median_ns for trial in trials], [0, 0])

    def test_invalid_workload_is_rejected_before_building(self):
        with patch.object(cli, "benchmark") as benchmark:
            with self.assertRaises(SystemExit) as raised:
                cli.main(["benchmark", "--size", "0"])
            self.assertEqual(raised.exception.code, 2)
            benchmark.assert_not_called()

    def test_budget_must_cover_both_kernels(self):
        with self.assertRaisesRegex(ValueError, "requires 2 kernel evaluations"):
            cli.benchmark(WorkloadSpec(), Budget(max_evaluations=1),
                          cc="cc", out=Path("unused.csv"))


@unittest.skipUnless(shutil.which("cc"), "requires a C compiler")
class BenchmarkTests(unittest.TestCase):
    def test_odd_size_emits_paired_valid_measurements(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "timings.csv"
            self.assertEqual(
                cli.main(["benchmark", "--size", "17", "--warmups", "1",
                          "--repeats", "2", "--out", str(output)]),
                0,
            )
            with output.open(newline="") as stream:
                rows = list(csv.DictReader(stream))

        self.assertEqual([row["variant"] for row in rows],
                         ["candidate_ikj", "reference_ijk", "reference_ijk", "candidate_ikj"])
        self.assertEqual([row["order"] for row in rows], ["1", "2", "1", "2"])
        self.assertTrue(all(row["status"] == "VALID" and int(row["runtime_ns"]) >= 0 for row in rows))
        self.assertEqual(len(rows[0]["source_sha256"]), 64)

    def test_incorrect_candidate_does_not_publish_timings(self):
        with tempfile.TemporaryDirectory() as directory:
            sources = Path(directory) / "kernels"
            shutil.copytree(cli.KERNEL_DIR, sources)
            candidate = sources / "candidate.c"
            code = candidate.read_text()
            candidate.write_text(code.replace("double factor = a[i * n + k];",
                                              "double factor = 2.0 * a[i * n + k];"))
            output = Path(directory) / "timings.csv"
            output.write_text("previous result\n")
            with patch.object(cli, "KERNEL_DIR", sources):
                status = cli.main(["benchmark", "--size", "3", "--out", str(output)])
            self.assertEqual(status, 1)
            self.assertEqual(output.read_text(), "previous result\n")


if __name__ == "__main__":
    unittest.main()
