"""Search a finite candidate space under one monotonic session deadline."""

from dataclasses import asdict, dataclass
from enum import StrEnum
import random
from time import monotonic
from typing import Protocol

from .config import CandidateConfig, ExperimentSpec
from .domain import Budget
from .runner import TrialOutcome, run_baseline, run_candidate


class StopReason(StrEnum):
    SPACE_EXHAUSTED = "space_exhausted"
    EVALUATION_CAP = "evaluation_cap"
    DEADLINE = "deadline"
    DUPLICATE_CANDIDATE = "duplicate_candidate"
    INVALID_CANDIDATE = "invalid_candidate"


class Planner(Protocol):
    def ask(self) -> CandidateConfig | None: ...
    def tell(self, outcome: TrialOutcome) -> None: ...


class OrderedPlanner:
    """A fixed-order planner used by the three non-adaptive baselines."""

    def __init__(self, candidates):
        self._candidates = iter(candidates)

    def ask(self) -> CandidateConfig | None:
        return next(self._candidates, None)

    def tell(self, outcome: TrialOutcome) -> None:
        """These baselines keep their policy fixed after an observation."""


def make_planner(name: str, spec: ExperimentSpec, seed: int) -> Planner:
    candidates = list(spec.candidates)
    if name == "random":
        random.Random(seed).shuffle(candidates)
    elif name == "heuristic":
        # Three double-precision tiles of side 32 require 24 KiB.
        target_tile = min(spec.workload.size, 32)

        def preference(candidate):
            return (
                candidate.loop_order != "ikj",
                candidate.tile_size is None,
                abs((candidate.tile_size or 0) - target_tile),
                -int(candidate.optimization[-1]),
                candidate.config_id,
            )

        candidates.sort(key=preference)
    elif name != "exhaustive":
        raise ValueError(f"unknown planner: {name}")
    return OrderedPlanner(candidates)


def ranked(trials: tuple[TrialOutcome, ...]) -> list[TrialOutcome]:
    scored = [(trial.objective_ns, trial.candidate.config_id, trial) for trial in trials]
    eligible = [(runtime, key, trial) for runtime, key, trial in scored if runtime is not None]
    return [trial for _, _, trial in sorted(eligible, key=lambda item: item[:2])]


@dataclass(frozen=True)
class SearchSession:
    spec: ExperimentSpec
    planner_name: str
    planner_seed: int
    budget: Budget
    baseline_requested: bool
    confirmation_limit: int
    stop_reason: StopReason
    wall_s: float
    trials: tuple[TrialOutcome, ...]
    baseline: TrialOutcome | None
    confirmation: tuple[TrialOutcome, ...]

    @property
    def complete_coverage(self) -> bool:
        return len(self.trials) == len(self.spec.candidates)

    def to_document(self) -> dict:
        def describe(trial):
            return {
                **asdict(trial),
                "config_id": trial.candidate.config_id,
                "summary": asdict(trial.summary),
                "objective_ns": trial.objective_ns,
            }

        selection = ranked(self.trials)
        confirmed = ranked(self.confirmation)
        return {
            "spec": asdict(self.spec),
            "planner": self.planner_name,
            "planner_seed": self.planner_seed,
            "budget": asdict(self.budget),
            "baseline_requested": self.baseline_requested,
            "confirmation_limit": self.confirmation_limit,
            "stop_reason": self.stop_reason,
            "wall_s": self.wall_s,
            "evaluations_used": len(self.trials),
            "complete_coverage": self.complete_coverage,
            "exhaustive_complete": (
                self.planner_name == "exhaustive" and self.stop_reason == StopReason.SPACE_EXHAUSTED
            ),
            "best_config_id": selection[0].candidate.config_id if selection else None,
            "confirmed_best_config_id": confirmed[0].candidate.config_id if confirmed else None,
            "selection": [describe(trial) for trial in self.trials],
            "baseline": describe(self.baseline) if self.baseline else None,
            "confirmation": [describe(trial) for trial in self.confirmation],
        }


def run_session(
    spec: ExperimentSpec,
    budget: Budget,
    *,
    planner_name: str = "random",
    planner_seed: int = 42,
    cc: str = "cc",
    baseline: bool = False,
    confirm: int = 0,
    clock=monotonic,
    planner: Planner | None = None,
    evaluate=run_candidate,
    evaluate_baseline=run_baseline,
) -> SearchSession:
    if type(confirm) is not int or confirm < 0:
        raise ValueError("confirm must be a nonnegative integer")
    started = clock()
    deadline = started + budget.max_wall_s

    def remaining():
        return deadline - clock()

    if planner is None:
        planner = make_planner(planner_name, spec, planner_seed)
    space = set(spec.candidates)
    seen = set()
    trials = []
    confirmation = []
    baseline_result = (
        evaluate_baseline(spec.workload, cc=cc, remaining=remaining)
        if baseline and remaining() > 0 else None
    )
    while True:
        if remaining() <= 0:
            stop = StopReason.DEADLINE
            break
        if len(seen) == len(space):
            stop = StopReason.SPACE_EXHAUSTED
            break
        if len(trials) >= budget.max_evaluations:
            stop = StopReason.EVALUATION_CAP
            break
        candidate = planner.ask()
        if candidate not in space:
            stop = StopReason.INVALID_CANDIDATE
            break
        if candidate.config_id in seen:
            stop = StopReason.DUPLICATE_CANDIDATE
            break
        if remaining() <= 0:
            stop = StopReason.DEADLINE
            break
        seen.add(candidate.config_id)
        trial = evaluate(spec.workload, candidate, cc=cc, remaining=remaining)
        trials.append(trial)
        planner.tell(trial)

    for finalist in ranked(tuple(trials))[:confirm]:
        if remaining() <= 0:
            break
        confirmation.append(evaluate(spec.workload, finalist.candidate, cc=cc, remaining=remaining))
    return SearchSession(spec, planner_name, planner_seed, budget, baseline, confirm, stop,
                         clock() - started, tuple(trials), baseline_result, tuple(confirmation))
