import csv
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from evolve import cli, runner
from evolve.domain import Budget, Candidate, WorkloadSpec


class MeasurementTests(unittest.TestCase):
    def test_timer_resolution_can_produce_zero_elapsed_time(self):
        workload = WorkloadSpec(warmups=0, repeats=1)
        trials = runner.parse_trials("1,1,reference_ijk,0\n1,2,candidate_ikj,0\n", workload)
        self.assertEqual([trial.candidate for trial in trials],
                         [Candidate.REFERENCE_IJK, Candidate.CANDIDATE_IKJ])
        self.assertEqual([trial.median_ns for trial in trials], [0, 0])

    def test_rejects_missing_out_of_order_and_malformed_measurements(self):
        for stdout, message in (
            ("1,1,reference_ijk,3\n", "number of measurements"),
            ("1,2,candidate_ikj,3\n1,1,reference_ijk,4\n", "sequence"),
            ("1,1,reference_ijk,abc\n1,2,candidate_ikj,4\n", "invalid runtime"),
            ('1,1,"reference_ijk,3\n1,2,candidate_ikj,4\n', "number of measurements"),
        ):
            with self.subTest(stdout=stdout), self.assertRaisesRegex(ValueError, message):
                runner.parse_trials(stdout, WorkloadSpec(warmups=0, repeats=1))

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


class FailureTests(unittest.TestCase):
    def test_failed_commands_preserve_published_file(self):
        version = subprocess.CompletedProcess([], 0, "test cc\n", "")
        built = subprocess.CompletedProcess([], 0, "", "")
        build_error = subprocess.CompletedProcess([], 1, "", "compiler diagnostic")
        malformed = subprocess.CompletedProcess([], 0, "invalid\n", "")
        cases = (
            (None, [], "compiler not found"),
            ("cc", [version, build_error], "build failed: compiler diagnostic"),
            ("cc", [version, built, subprocess.TimeoutExpired([], 1)], "benchmark timed out"),
            ("cc", [version, built, malformed], "number of measurements"),
        )
        for compiler, commands, diagnostic in cases:
            with self.subTest(diagnostic=diagnostic), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "previous.csv"
                output.write_text("published\n")
                errors = StringIO()
                with (
                    patch.object(runner.shutil, "which", return_value=compiler),
                    patch.object(runner.subprocess, "run", side_effect=commands),
                    redirect_stderr(errors),
                ):
                    self.assertEqual(cli.main(["benchmark", "--out", str(output)]), 1)
                self.assertIn(diagnostic, errors.getvalue())
                self.assertEqual(output.read_text(), "published\n")

    def test_failed_csv_replacement_preserves_file_and_cleans_temp(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "previous.csv"
            output.write_text("published\n")
            with patch.object(cli.os, "replace", side_effect=OSError("write failed")):
                with self.assertRaisesRegex(OSError, "write failed"):
                    cli.write_csv(output, {}, ())
            self.assertEqual(output.read_text(), "published\n")
            self.assertEqual(list(output.parent.iterdir()), [output])


@unittest.skipUnless(shutil.which("cc"), "requires a C compiler")
class BenchmarkTests(unittest.TestCase):
    def test_python_runner_returns_trials_and_metadata(self):
        result = runner.run_paired(WorkloadSpec(size=5, repeats=1), Budget())
        self.assertEqual(result.metadata["size"], 5)
        self.assertEqual(result.metadata["status"], "VALID")
        self.assertEqual([trial.candidate for trial in result.trials], list(Candidate))
        self.assertEqual([len(trial.measurements) for trial in result.trials], [1, 1])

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
            shutil.copytree(runner.KERNEL_DIR, sources)
            candidate = sources / "candidate.c"
            code = candidate.read_text()
            candidate.write_text(code.replace("double factor = a[i * n + k];",
                                              "double factor = 2.0 * a[i * n + k];"))
            output = Path(directory) / "timings.csv"
            output.write_text("previous result\n")
            with patch.object(runner, "KERNEL_DIR", sources):
                status = cli.main(["benchmark", "--size", "3", "--out", str(output)])
            self.assertEqual(status, 1)
            self.assertEqual(output.read_text(), "previous result\n")


if __name__ == "__main__":
    unittest.main()
