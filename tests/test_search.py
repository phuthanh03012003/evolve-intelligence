import shutil
import unittest
from dataclasses import replace

from evolve.config import CandidateConfig, ExperimentSpec
from evolve.domain import Budget, Measurement, WorkloadSpec
from evolve.runner import TrialOutcome, TrialStatus
from evolve.search import OrderedPlanner, StopReason, run_session


class FakeClock:
    value = 0

    def __call__(self):
        return self.value


def valid(workload, candidate, **kwargs):
    return TrialOutcome(candidate, workload, TrialStatus.VALID, "complete", {},
                        (Measurement(1, 1, 8), Measurement(2, 1, 12)))


class SearchTests(unittest.TestCase):
    spec = ExperimentSpec(
        WorkloadSpec(size=64, repeats=2),
        (CandidateConfig("ijk"), CandidateConfig("ikj"), CandidateConfig("ikj", 32)),
    )

    def test_random_is_reproducible_and_compared_at_equal_cap(self):
        def run(name):
            return run_session(self.spec, Budget(2), planner_name=name, planner_seed=19,
                               evaluate=valid)
        first, second = run("random"), run("random")
        self.assertEqual([trial.candidate for trial in first.trials],
                         [trial.candidate for trial in second.trials])
        self.assertEqual(len({trial.candidate for trial in first.trials}), 2)
        heuristic = run("heuristic")
        self.assertEqual(heuristic.trials[0].candidate, CandidateConfig("ikj", 32))
        self.assertEqual(len(heuristic.trials), len(first.trials))
        self.assertEqual(first.stop_reason, StopReason.EVALUATION_CAP)

    def test_exhaustive_marks_full_and_partial_coverage(self):
        partial = run_session(self.spec, Budget(2), planner_name="exhaustive", evaluate=valid)
        complete = run_session(self.spec, Budget(3), planner_name="exhaustive", evaluate=valid)
        self.assertFalse(partial.to_document()["exhaustive_complete"])
        self.assertTrue(complete.to_document()["exhaustive_complete"])
        self.assertEqual(complete.stop_reason, StopReason.SPACE_EXHAUSTED)
        self.assertEqual([trial.candidate for trial in complete.trials], list(self.spec.candidates))

    def test_expiration_before_launch(self):
        clock = FakeClock()

        class SlowProposal(OrderedPlanner):
            def ask(self):
                clock.value = 1
                return super().ask()

        result = run_session(self.spec, Budget(3, 1), clock=clock,
                             planner=SlowProposal(self.spec.candidates), evaluate=valid)
        self.assertEqual(result.trials, ())
        self.assertEqual(result.stop_reason, StopReason.DEADLINE)

    def test_timeout_during_trial_counts_attempt(self):
        clock = FakeClock()

        def time_out(workload, candidate, *, cc, remaining):
            self.assertEqual(remaining(), 1)
            clock.value = 1
            return TrialOutcome(candidate, workload, TrialStatus.TIMEOUT, "benchmark", {})

        result = run_session(self.spec, Budget(3, 1), clock=clock, evaluate=time_out, confirm=2)
        self.assertEqual(result.stop_reason, StopReason.DEADLINE)
        self.assertEqual(result.to_document()["evaluations_used"], 1)
        self.assertIsNone(result.to_document()["best_config_id"])

    def test_failed_attempt_uses_slot_and_duplicates_never_launch(self):
        duplicate = self.spec.candidates[0]
        planner = OrderedPlanner((duplicate, duplicate))

        def fail(workload, candidate, **kwargs):
            return TrialOutcome(candidate, workload, TrialStatus.BUILD_ERROR, "build", {})

        result = run_session(self.spec, Budget(3), planner=planner, evaluate=fail)
        self.assertEqual(result.stop_reason, StopReason.DUPLICATE_CANDIDATE)
        self.assertEqual(len(result.trials), 1)
        self.assertIsNone(result.to_document()["best_config_id"])

    def test_confirmation_is_separate_and_zeros_are_unrankable(self):
        outcome = valid(self.spec.workload, self.spec.candidates[0])
        self.assertEqual(outcome.summary.iqr_ns, 2)
        mixed = replace(outcome, measurements=(Measurement(1, 1, 0), Measurement(2, 1, 12)))
        self.assertEqual(mixed.summary.median_ns, 6)
        self.assertIsNone(mixed.objective_ns)
        single = replace(outcome, measurements=(Measurement(1, 1, 3),))
        self.assertIsNone(single.summary.iqr_ns)
        session = run_session(self.spec, Budget(1), confirm=2, baseline=True, evaluate=valid,
                              evaluate_baseline=lambda workload, **kwargs:
                              valid(workload, CandidateConfig("ijk"), **kwargs))
        document = session.to_document()
        self.assertEqual(document["evaluations_used"], 1)
        self.assertEqual(len(document["confirmation"]), 1)
        self.assertEqual(document["selection"][0]["summary"]["samples"], 2)
        self.assertIsNotNone(document["baseline"])

    @unittest.skipUnless(shutil.which("cc"), "requires a C compiler")
    def test_real_c_search_smoke(self):
        spec = replace(self.spec, workload=WorkloadSpec(size=17, warmups=0, repeats=2))
        session = run_session(spec, Budget(2), planner_seed=3)
        self.assertEqual(len(session.trials), 2)
        self.assertTrue(all(trial.status == TrialStatus.VALID for trial in session.trials))
