"""Warmup, cosine warm restarts, and a global Lipschitz ceiling."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.distributed as dist


@dataclass
class LongHorizonScheduler:
    base_rate: float
    minimum_rate: float
    warmup_steps: int
    cycle_steps: int
    cycle_multiplier: float = 2.0
    peak_decay: float = 0.9
    lipschitz_factor: float = 0.5
    lipschitz_decay: float = 0.95
    epsilon: float = 1.0e-12
    step_number: int = 0
    cycle_index: int = 0
    cycle_start: int = 0
    current_cycle_steps: int = 0
    lipschitz_ema: float = 0.0

    def __post_init__(self) -> None:
        if self.current_cycle_steps == 0:
            self.current_cycle_steps = self.cycle_steps
        if min(self.base_rate, self.minimum_rate, self.cycle_steps, self.lipschitz_factor) <= 0:
            raise ValueError("scheduler rates and cycle must be positive")
        if self.minimum_rate > self.base_rate or self.warmup_steps < 0:
            raise ValueError("invalid warmup or minimum rate")
        if self.cycle_multiplier < 1 or not 0 < self.peak_decay <= 1:
            raise ValueError("invalid restart profile")
        if not 0 <= self.lipschitz_decay < 1:
            raise ValueError("invalid Lipschitz smoothing")

    def cosine_rate(self) -> float:
        peak = self.base_rate * self.peak_decay**self.cycle_index
        phase = min(1.0, (self.step_number - self.cycle_start) / max(self.current_cycle_steps, 1))
        return self.minimum_rate + 0.5 * (peak - self.minimum_rate) * (1 + math.cos(math.pi * phase))

    def rate(self) -> float:
        if self.warmup_steps and self.step_number < self.warmup_steps:
            fraction = (self.step_number + 1) / self.warmup_steps
            candidate = self.minimum_rate + fraction * (self.base_rate - self.minimum_rate)
        else:
            candidate = self.cosine_rate()
        if self.lipschitz_ema > self.epsilon:
            candidate = min(candidate, self.lipschitz_factor / (self.lipschitz_ema + self.epsilon))
        return max(self.minimum_rate, candidate)

    @staticmethod
    def _global_norm_squared(tensors: list[torch.Tensor]) -> float:
        if not tensors:
            return 0.0
        device = tensors[0].device
        total = torch.zeros((), dtype=torch.float64, device=device)
        for tensor in tensors:
            total.add_(tensor.detach().double().square().sum())
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(total, op=dist.ReduceOp.SUM)
        return float(total)

    def advance_after_commit(
        self,
        *,
        parameter_before: dict[str, torch.Tensor],
        parameter_after: dict[str, torch.Tensor],
        gradient_before: dict[str, torch.Tensor],
        gradient_after: dict[str, torch.Tensor] | None = None,
    ) -> None:
        if set(parameter_before) != set(parameter_after):
            raise ValueError("scheduler parameter ownership changed")
        displacement = [parameter_after[name] - parameter_before[name] for name in parameter_before]
        if gradient_after is not None and set(gradient_before) == set(gradient_after):
            gradient_change = [gradient_after[name] - gradient_before[name] for name in gradient_before]
            denominator = math.sqrt(self._global_norm_squared(displacement))
            if denominator > self.epsilon:
                estimate = math.sqrt(self._global_norm_squared(gradient_change)) / denominator
                if math.isfinite(estimate):
                    self.lipschitz_ema = (
                        estimate
                        if self.lipschitz_ema == 0
                        else self.lipschitz_decay * self.lipschitz_ema
                        + (1 - self.lipschitz_decay) * estimate
                    )
        self.step_number += 1
        if self.step_number - self.cycle_start >= self.current_cycle_steps:
            self.cycle_start += self.current_cycle_steps
            self.cycle_index += 1
            self.current_cycle_steps = max(1, int(round(self.current_cycle_steps * self.cycle_multiplier)))

    def state_dict(self) -> dict:
        return {
            "base_rate": self.base_rate,
            "minimum_rate": self.minimum_rate,
            "warmup_steps": self.warmup_steps,
            "cycle_steps": self.cycle_steps,
            "cycle_multiplier": self.cycle_multiplier,
            "peak_decay": self.peak_decay,
            "lipschitz_factor": self.lipschitz_factor,
            "lipschitz_decay": self.lipschitz_decay,
            "epsilon": self.epsilon,
            "step_number": self.step_number,
            "cycle_index": self.cycle_index,
            "cycle_start": self.cycle_start,
            "current_cycle_steps": self.current_cycle_steps,
            "lipschitz_ema": self.lipschitz_ema,
        }

    def load_state_dict(self, state: dict) -> None:
        immutable = (
            "base_rate",
            "minimum_rate",
            "warmup_steps",
            "cycle_steps",
            "cycle_multiplier",
            "peak_decay",
            "lipschitz_factor",
            "lipschitz_decay",
        )
        for name in immutable:
            if getattr(self, name) != state[name]:
                raise ValueError(f"scheduler configuration mismatch for {name}")
        self.step_number = int(state["step_number"])
        self.cycle_index = int(state["cycle_index"])
        self.cycle_start = int(state["cycle_start"])
        self.current_cycle_steps = int(state["current_cycle_steps"])
        self.lipschitz_ema = float(state["lipschitz_ema"])
