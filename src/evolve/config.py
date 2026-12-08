"""Validated, deterministic experiment specifications."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

from .domain import WorkloadSpec

LOOP_ORDERS = ("ijk", "ikj", "jik", "jki", "kij", "kji")
OPTIMIZATIONS = ("-O0", "-O1", "-O2", "-O3")


def canonical_json(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class CandidateConfig:
    loop_order: str
    tile_size: int | None = None
    optimization: str = "-O3"

    def __post_init__(self) -> None:
        if self.loop_order not in LOOP_ORDERS:
            raise ValueError(f"loop_order must be one of {', '.join(LOOP_ORDERS)}")
        if self.tile_size is not None:
            if type(self.tile_size) is not int or not 1 <= self.tile_size <= 2048:
                raise ValueError("tile_size must be null or an integer from 1 to 2048")
            if self.loop_order != "ikj":
                raise ValueError("tile_size is only supported for ikj")
        if self.optimization not in OPTIMIZATIONS:
            raise ValueError(f"optimization must be one of {', '.join(OPTIMIZATIONS)}")

    @property
    def canonical(self) -> str:
        return canonical_json({
            "loop_order": self.loop_order,
            "tile_size": self.tile_size,
            "optimization": self.optimization,
        })

    @property
    def config_id(self) -> str:
        return sha256(self.canonical.encode()).hexdigest()


@dataclass(frozen=True)
class ExperimentSpec:
    workload: WorkloadSpec
    candidates: tuple[CandidateConfig, ...]

    @classmethod
    def load(cls, path: Path) -> "ExperimentSpec":
        def unique_object(pairs):
            result = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"duplicate JSON field: {key}")
                result[key] = value
            return result

        return cls.from_document(json.loads(path.read_text(encoding="utf-8"),
                                            object_pairs_hook=unique_object))

    @classmethod
    def from_document(cls, value: object) -> "ExperimentSpec":
        root = _fields(value, "spec", {"workload", "search_space"})
        raw_workload = _fields(root.get("workload"), "workload",
                               {"size", "seed", "warmups", "repeats"})
        space = _fields(root.get("search_space"), "search_space",
                        {"loop_orders", "tile_sizes", "optimizations"})
        orders = _choices(space, "loop_orders", ["ijk", "ikj", "jik", "jki", "kij", "kji"],
                          lambda item: item in LOOP_ORDERS)
        tiles = _choices(space, "tile_sizes", [None],
                         lambda item: item is None or type(item) is int and 1 <= item <= 2048)
        opts = _choices(space, "optimizations", ["-O3"], lambda item: item in OPTIMIZATIONS)
        if any(tile is not None for tile in tiles) and "ikj" not in orders:
            raise ValueError("search_space.tile_sizes requires ikj in loop_orders")
        candidates = tuple(
            CandidateConfig(order, tile, opt)
            for order, tile, opt in product(
                (order for order in LOOP_ORDERS if order in orders),
                sorted(set(tiles), key=lambda tile: 0 if tile is None else tile),
                (opt for opt in OPTIMIZATIONS if opt in opts),
            )
            if tile is None or order == "ikj"
        )
        return cls(WorkloadSpec(**raw_workload), candidates)


def _fields(value, name, allowed):
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    unexpected = value.keys() - allowed
    if unexpected:
        raise ValueError(f"unknown {name} field: {sorted(unexpected)[0]}")
    return value


def _choices(space, field, default, allowed):
    values = space.get(field, default)
    if not isinstance(values, list) or not values or not all(allowed(value) for value in values):
        raise ValueError(f"invalid search_space.{field} value")
    return values
