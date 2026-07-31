"""Commit-aware FP32 exponential moving average state."""

from __future__ import annotations

import torch


class EMAState:
    def __init__(
        self,
        parameters: dict[str, torch.Tensor],
        *,
        maximum_decay: float = 0.9999,
        power: float = 0.75,
        offset: float = 10.0,
    ) -> None:
        if not 0 <= maximum_decay < 1 or power <= 0 or offset <= 0:
            raise ValueError("invalid EMA decay profile")
        self.maximum_decay = float(maximum_decay)
        self.power = float(power)
        self.offset = float(offset)
        self.updates = 0
        self.shadow = {
            name: value.detach().float().clone().contiguous()
            for name, value in parameters.items()
        }

    def decay(self) -> float:
        return min(
            self.maximum_decay,
            1.0 - (self.updates + self.offset) ** (-self.power),
        )

    @torch.no_grad()
    def update(self, parameters: dict[str, torch.Tensor], *, committed: bool) -> float:
        if not committed:
            return self.decay()
        if set(parameters) != set(self.shadow):
            raise ValueError("EMA parameter ownership changed")
        decay = self.decay()
        for name, value in parameters.items():
            if value.shape != self.shadow[name].shape:
                raise ValueError(f"EMA shape mismatch for {name}")
            if not bool(torch.isfinite(value).all()):
                raise FloatingPointError(f"EMA source parameter {name} is nonfinite")
            self.shadow[name].mul_(decay).add_(value.detach().float(), alpha=1 - decay)
        self.updates += 1
        return decay

    def state_dict(self) -> dict:
        return {
            "updates": self.updates,
            "maximum_decay": self.maximum_decay,
            "power": self.power,
            "offset": self.offset,
            "shadow": {name: value.detach().cpu() for name, value in self.shadow.items()},
        }

    def load_state_dict(self, state: dict, parameters: dict[str, torch.Tensor]) -> None:
        if set(state["shadow"]) != set(parameters):
            raise ValueError("EMA checkpoint ownership mismatch")
        self.updates = int(state["updates"])
        self.maximum_decay = float(state["maximum_decay"])
        self.power = float(state["power"])
        self.offset = float(state["offset"])
        for name, parameter in parameters.items():
            value = state["shadow"][name].to(parameter.device, dtype=torch.float32)
            if value.shape != parameter.shape or not bool(torch.isfinite(value).all()):
                raise ValueError(f"EMA checkpoint tensor is incompatible for {name}")
            self.shadow[name] = value.contiguous()

    def copy_to(self, parameters: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter.copy_(self.shadow[name].to(parameter.dtype))
