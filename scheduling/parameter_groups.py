"""Gradient-scale-balanced rates for established initialization-map groups."""

from __future__ import annotations

import math

import torch
import torch.distributed as dist


GROUPS = {
    "spatial": ("ux", "bx"),
    "normal": ("un", "bn"),
    "curvature": ("ub", "bb"),
    "appearance": ("ua", "ba"),
}


class AdaptiveParameterGroups:
    def __init__(self, *, decay: float = 0.95, minimum: float = 0.25, maximum: float = 4.0) -> None:
        if not 0 <= decay < 1 or not 0 < minimum <= 1 <= maximum:
            raise ValueError("invalid adaptive parameter-group profile")
        self.decay = decay
        self.minimum = minimum
        self.maximum = maximum
        self.norm_ema = {name: 0.0 for name in GROUPS}
        self.updates = 0

    def update(self, gradients: dict[str, torch.Tensor]) -> None:
        if set(gradients) != {name for values in GROUPS.values() for name in values}:
            raise ValueError("parameter-group gradient ownership changed")
        device = next(iter(gradients.values())).device
        for group, names in GROUPS.items():
            total = torch.zeros((), dtype=torch.float64, device=device)
            for name in names:
                total.add_(gradients[name].double().square().sum())
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(total, op=dist.ReduceOp.SUM)
            norm = math.sqrt(float(total))
            self.norm_ema[group] = norm if self.updates == 0 else self.decay * self.norm_ema[group] + (1 - self.decay) * norm
        self.updates += 1

    def scales(self) -> dict[str, float]:
        positive = [value for value in self.norm_ema.values() if value > 0]
        if not positive:
            return {name: 1.0 for values in GROUPS.values() for name in values}
        geometric = math.exp(sum(math.log(value) for value in positive) / len(positive))
        result = {}
        for group, names in GROUPS.items():
            norm = max(self.norm_ema[group], 1.0e-12)
            scale = min(self.maximum, max(self.minimum, math.sqrt(geometric / norm)))
            for name in names:
                result[name] = scale
        return result

    def rates(self, base_rate: float) -> dict[str, float]:
        return {name: base_rate * scale for name, scale in self.scales().items()}

    def state_dict(self) -> dict:
        return {"decay": self.decay, "minimum": self.minimum, "maximum": self.maximum, "updates": self.updates, "norm_ema": dict(self.norm_ema)}

    def load_state_dict(self, state: dict) -> None:
        if (self.decay, self.minimum, self.maximum) != (state["decay"], state["minimum"], state["maximum"]):
            raise ValueError("adaptive parameter-group configuration mismatch")
        self.updates = int(state["updates"])
        self.norm_ema = {name: float(value) for name, value in state["norm_ema"].items()}
