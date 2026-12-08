"""Types for the CPU matmul benchmark, independent of the CLI and CSV."""

from dataclasses import dataclass
from enum import StrEnum
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class WorkloadSpec:
    """Describe one square-matrix workload and its measurement protocol."""

    size: int = 256
    seed: int = 42
    warmups: int = 2
    repeats: int = 7

    def __post_init__(self) -> None:
        for name, minimum, maximum in (
            ("size", 1, 2048),
            ("seed", 0, 2**32 - 1),
            ("warmups", 0, 100),
            ("repeats", 1, 100),
        ):
            value = getattr(self, name)
            if type(value) is not int or not minimum <= value <= maximum:
                raise ValueError(f"--{name} must be an integer from {minimum} to {maximum}")


class Candidate(StrEnum):
    """Identify a supported kernel by its stable benchmark name."""

    REFERENCE_IJK = "reference_ijk"
    CANDIDATE_IKJ = "candidate_ikj"


@dataclass(frozen=True)
class Budget:
    """Limit the number of kernels evaluated and the process wall time."""

    max_evaluations: int = 2
    max_wall_s: float = 30

    def __post_init__(self) -> None:
        if type(self.max_evaluations) is not int or self.max_evaluations < 1:
            raise ValueError("max_evaluations must be a positive integer")
        if not isfinite(self.max_wall_s) or self.max_wall_s <= 0:
            raise ValueError("--timeout must be a finite positive number")


@dataclass(frozen=True)
class Measurement:
    """One timed repetition, with its position within the paired run."""

    repetition: int
    order: int
    runtime_ns: int


@dataclass(frozen=True)
class TrialResult:
    """Measurements for one kernel that passed the correctness checks."""

    candidate: Candidate
    measurements: tuple[Measurement, ...]

    def __post_init__(self) -> None:
        if not self.measurements:
            raise ValueError("a trial must contain at least one measurement")

    @property
    def median_ns(self) -> int | float:
        return median(measurement.runtime_ns for measurement in self.measurements)
