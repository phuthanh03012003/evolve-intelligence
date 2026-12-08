"""Versioned benchmark provenance and portable environment metadata."""

from datetime import datetime, timezone
from hashlib import sha256
import os
from pathlib import Path
import resource
import subprocess

from .config import canonical_json

SCHEMA_VERSION = 1
PROTOCOL = {
    "version": 1,
    "objective": "minimize_median_kernel_runtime_ns",
    "constraints": {"finite_results": True, "atol": 1e-10, "rtol": 1e-9},
    "clock": "CLOCK_MONOTONIC",
    "threads_per_kernel": 1,
    "input_generator": "lcg32-double-v1",
    "timed_scope": "kernel_only",
    "ranking_policy": "valid_with_no_below_resolution_samples",
    "quartiles": "inclusive_linear_interpolation",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def stable_id(value: object) -> str:
    return sha256(canonical_json(value).encode()).hexdigest()


def code_revision(timeout: float) -> str | None:
    root = Path(__file__).resolve().parents[2]
    if not (root / ".git").exists() or timeout <= 0:
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            capture_output=True, text=True, check=True, timeout=min(timeout, 2),
        )
    except (subprocess.SubprocessError, OSError):
        return None
    return result.stdout.strip() or None


def environment_limits() -> dict[str, int | None]:
    def soft_limit(kind: int) -> int | None:
        value, _ = resource.getrlimit(kind)
        return None if value == resource.RLIM_INFINITY else value

    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        memory = memory if memory > 0 else None
    except (ValueError, OSError):
        memory = None
    return {
        "logical_cpus": os.cpu_count(),
        "affinity_cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "physical_memory_bytes": memory,
        "address_space_soft_limit_bytes": soft_limit(resource.RLIMIT_AS),
        "cpu_time_soft_limit_s": soft_limit(resource.RLIMIT_CPU),
    }


def environment_fields(environment: dict) -> dict:
    # Build artefact identity belongs to each trial, separately from host identity.
    return {key: value for key, value in environment.items()
            if key not in {"reference_flags", "candidate_flags", "source_sha256"}}
