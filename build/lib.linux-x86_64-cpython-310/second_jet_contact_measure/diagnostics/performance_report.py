"""Measured-stage timing and deployment-memory projections."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Callable, TypeVar

import torch


T = TypeVar("T")


@dataclass(frozen=True)
class Timing:
    """One measured wall-clock interval."""

    stage: str
    seconds: float


@dataclass(frozen=True)
class PerformanceReport:
    """Measured timings and memory, plus explicitly analytical projections."""

    measured_device: str | None
    timings: tuple[Timing, ...]
    peak_pinned_host_bytes: int | None
    peak_cuda_bytes_per_device: tuple[int, ...]
    analytical_memory_projection: tuple[dict[str, object], ...]

    def to_jsonable(self) -> dict[str, object]:
        """Return a deterministic JSON-compatible record."""
        return asdict(self)


def measure(stage: str, operation: Callable[[], T]) -> tuple[T, Timing]:
    """Execute a synchronous host operation and return measured wall time."""
    start = time.perf_counter()
    value = operation()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return value, Timing(stage, time.perf_counter() - start)


def analytical_projections(per_object_bytes: int) -> tuple[dict[str, object], ...]:
    """Project storage-only capacity without claiming throughput measurements."""
    projections = []
    for family, memory_gib in (("A6000", 48), ("A100-80GB", 80)):
        for count in (2, 3, 4):
            total_bytes = count * memory_gib * 1024**3
            projections.append(
                {
                    "gpu_family": family,
                    "gpu_count": count,
                    "aggregate_memory_bytes": total_bytes,
                    "per_object_bytes": per_object_bytes,
                    "storage_only_object_capacity": total_bytes // per_object_bytes
                    if per_object_bytes > 0
                    else None,
                    "measurement_kind": "analytical memory projection",
                }
            )
    return tuple(projections)
