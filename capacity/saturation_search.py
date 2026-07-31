"""Bounded empirical search at the full forward/backward/optimizer boundary."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Callable


@dataclass(frozen=True)
class CapacityProfile:
    object_batch: int
    view_microbatch: int
    contact_chunk: int
    prefetch_depth: int
    gradient_accumulation: int
    solver_workspace_mib: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class CandidateMeasurement:
    profile: CapacityProfile
    peak_bytes: tuple[int, ...]
    total_bytes: tuple[int, ...]
    step_seconds: float
    valid_contacts: int
    stable: bool

    @property
    def throughput(self) -> float:
        return self.valid_contacts / max(self.step_seconds, 1.0e-12)

    @property
    def utilization(self) -> tuple[float, ...]:
        return tuple(peak / total for peak, total in zip(self.peak_bytes, self.total_bytes))


def _expansions(profile: CapacityProfile, bounds: CapacityProfile) -> tuple[CapacityProfile, ...]:
    values = []
    for field in ("object_batch", "view_microbatch", "contact_chunk", "prefetch_depth", "solver_workspace_mib"):
        current = getattr(profile, field)
        upper = getattr(bounds, field)
        if current < upper:
            values.append(replace(profile, **{field: min(upper, max(current + 1, current * 2))}))
    if profile.gradient_accumulation > bounds.gradient_accumulation:
        values.append(
            replace(profile, gradient_accumulation=max(bounds.gradient_accumulation, profile.gradient_accumulation // 2))
        )
    return tuple(values)


def saturation_search(
    initial: CapacityProfile,
    upper: CapacityProfile,
    measure: Callable[[CapacityProfile], CandidateMeasurement],
    *,
    usable_bytes: tuple[int, ...],
    max_trials: int = 24,
) -> tuple[CapacityProfile, tuple[CandidateMeasurement, ...]]:
    if max_trials <= 0 or not usable_bytes:
        raise ValueError("capacity search requires trials and device budgets")
    queue = [initial]
    seen: set[tuple[int, ...]] = set()
    feasible: list[CandidateMeasurement] = []
    history: list[CandidateMeasurement] = []
    while queue and len(history) < max_trials:
        candidate = queue.pop(0)
        key = tuple(asdict(candidate).values())
        if key in seen:
            continue
        seen.add(key)
        result = measure(candidate)
        history.append(result)
        fits = len(result.peak_bytes) == len(usable_bytes) and all(
            peak <= budget for peak, budget in zip(result.peak_bytes, usable_bytes)
        )
        if result.stable and fits:
            feasible.append(result)
            queue.extend(_expansions(candidate, upper))
    if not feasible:
        raise RuntimeError("no stable workload fits the explicit VRAM budget")
    best = max(feasible, key=lambda item: (item.throughput, item.valid_contacts, -item.step_seconds))
    return best.profile, tuple(history)
