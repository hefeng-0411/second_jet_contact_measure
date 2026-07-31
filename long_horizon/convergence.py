"""Windowed nonconvex convergence diagnostics without global-optimum claims."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import torch


@dataclass
class ConvergenceTracker:
    window: int
    energy_slope_tolerance: float
    gradient_tolerance: float
    update_tolerance: float
    decay: float = 0.98
    energy_ema: float | None = None
    gradient_ema: float | None = None
    update_ema: float | None = None
    energies: deque[float] = field(init=False)

    def __post_init__(self) -> None:
        if self.window < 2:
            raise ValueError("convergence window must contain at least two steps")
        self.energies = deque(maxlen=self.window)

    def update(self, energy: float, gradient_norm: float, update_norm: float) -> dict:
        values = (energy, gradient_norm, update_norm)
        if not all(torch.isfinite(torch.tensor(values))):
            raise FloatingPointError("nonfinite convergence statistic")
        self.energy_ema = energy if self.energy_ema is None else self.decay * self.energy_ema + (1 - self.decay) * energy
        self.gradient_ema = gradient_norm if self.gradient_ema is None else self.decay * self.gradient_ema + (1 - self.decay) * gradient_norm
        self.update_ema = update_norm if self.update_ema is None else self.decay * self.update_ema + (1 - self.decay) * update_norm
        self.energies.append(self.energy_ema)
        slope = None
        if len(self.energies) == self.window:
            y = torch.tensor(tuple(self.energies), dtype=torch.float64)
            x = torch.arange(self.window, dtype=torch.float64)
            centered = x - x.mean()
            slope = float((centered * (y - y.mean())).sum() / centered.square().sum())
        converged = (
            len(self.energies) == self.window
            and slope is not None
            and abs(slope) < self.energy_slope_tolerance
            and self.gradient_ema < self.gradient_tolerance
            and self.update_ema < self.update_tolerance
        )
        return {
            "energy_ema": self.energy_ema,
            "gradient_ema": self.gradient_ema,
            "update_ema": self.update_ema,
            "energy_slope": slope,
            "stationary_candidate": converged,
            "certified_global_optimum": False,
        }

    def state_dict(self) -> dict:
        """Return every mutable value that can affect a future stop decision."""
        return {
            "window": self.window,
            "energy_slope_tolerance": self.energy_slope_tolerance,
            "gradient_tolerance": self.gradient_tolerance,
            "update_tolerance": self.update_tolerance,
            "decay": self.decay,
            "energy_ema": self.energy_ema,
            "gradient_ema": self.gradient_ema,
            "update_ema": self.update_ema,
            "energies": list(self.energies),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore a convergence trajectory without changing configured policy."""
        policy = {
            "window": self.window,
            "energy_slope_tolerance": self.energy_slope_tolerance,
            "gradient_tolerance": self.gradient_tolerance,
            "update_tolerance": self.update_tolerance,
            "decay": self.decay,
        }
        for name, expected in policy.items():
            if state.get(name) != expected:
                raise ValueError(f"convergence policy mismatch for {name}")
        energies = [float(value) for value in state.get("energies", [])]
        if len(energies) > self.window:
            raise ValueError("convergence history exceeds configured window")
        scalar_values = energies + [
            float(value)
            for value in (
                state.get("energy_ema"),
                state.get("gradient_ema"),
                state.get("update_ema"),
            )
            if value is not None
        ]
        if scalar_values and not bool(torch.isfinite(torch.tensor(scalar_values)).all()):
            raise ValueError("convergence state contains nonfinite values")
        self.energy_ema = state.get("energy_ema")
        self.gradient_ema = state.get("gradient_ema")
        self.update_ema = state.get("update_ema")
        self.energies.clear()
        self.energies.extend(energies)
