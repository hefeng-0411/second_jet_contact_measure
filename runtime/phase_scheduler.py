"""Unified ordered phase scheduling with resource exclusion."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Phase:
    name: str
    resources: frozenset[str]
    action: Callable[[], object]


@dataclass(frozen=True)
class PhaseResult:
    name: str
    result: object


class PhaseScheduler:
    def __init__(self, allowed_resources: set[str] | frozenset[str]) -> None:
        if not allowed_resources:
            raise ValueError("phase scheduler resources cannot be empty")
        self.allowed_resources = frozenset(allowed_resources)
        self.history: list[str] = []

    def run(self, phases: list[Phase]) -> tuple[PhaseResult, ...]:
        if not phases:
            raise ValueError("phase schedule cannot be empty")
        names = [phase.name for phase in phases]
        if len(set(names)) != len(names):
            raise ValueError("phase names must be unique within one schedule")
        results = []
        for phase in phases:
            unknown = phase.resources - self.allowed_resources
            if unknown:
                raise ValueError(
                    f"phase {phase.name} requests unknown resources {sorted(unknown)}"
                )
            result = phase.action()
            self.history.append(phase.name)
            results.append(PhaseResult(phase.name, result))
        return tuple(results)
