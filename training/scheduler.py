"""Deterministic warmup-cosine scalar scheduler."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class WarmupCosineScheduler:
    base_rate: float
    total_steps: int
    warmup_steps: int = 0
    minimum_ratio: float = 0.1
    step_number: int = 0

    def __post_init__(self) -> None:
        if self.base_rate <= 0 or self.total_steps <= 0:
            raise ValueError("scheduler rate and total steps must be positive")
        if not 0 <= self.warmup_steps < self.total_steps:
            raise ValueError("warmup steps must lie in the schedule")
        if not 0 <= self.minimum_ratio <= 1:
            raise ValueError("minimum ratio must lie in [0,1]")

    def rate(self) -> float:
        if self.warmup_steps and self.step_number < self.warmup_steps:
            return self.base_rate * (self.step_number + 1) / self.warmup_steps
        denominator = max(1, self.total_steps - self.warmup_steps)
        progress = min(
            1.0,
            max(0.0, (self.step_number - self.warmup_steps) / denominator),
        )
        ratio = self.minimum_ratio + 0.5 * (1 - self.minimum_ratio) * (
            1 + math.cos(math.pi * progress)
        )
        return self.base_rate * ratio

    def advance(self) -> None:
        if self.step_number >= self.total_steps:
            raise ValueError("scheduler exceeded configured total steps")
        self.step_number += 1

    def state_dict(self) -> dict:
        return {
            "base_rate": self.base_rate,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "minimum_ratio": self.minimum_ratio,
            "step_number": self.step_number,
        }

    def load_state_dict(self, state: dict) -> None:
        if int(state["total_steps"]) != self.total_steps:
            raise ValueError("scheduler total-step mismatch")
        self.step_number = int(state["step_number"])
