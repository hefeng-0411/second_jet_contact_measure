"""Deterministic Eisenstat-Walker inexact Newton forcing."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class InexactNewtonForcing:
    gamma: float = 0.9
    exponent: float = 1.5
    minimum: float = 1.0e-4
    maximum: float = 0.5

    def __post_init__(self) -> None:
        if not 0 < self.gamma <= 1 or self.exponent <= 0:
            raise ValueError("Newton forcing parameters are invalid")
        if not 0 < self.minimum <= self.maximum < 1:
            raise ValueError("Newton forcing bounds must lie in (0,1)")

    def next(self, residual_current: float, residual_next: float) -> float:
        if residual_current < 0 or residual_next < 0:
            raise ValueError("Newton residuals must be nonnegative")
        raw = self.gamma * (
            residual_next / max(residual_current, 1.0e-30)
        ) ** self.exponent
        return min(self.maximum, max(self.minimum, raw))

    def satisfied(
        self,
        linear_residual_norm: float,
        nonlinear_residual_norm: float,
        forcing: float,
    ) -> bool:
        if min(linear_residual_norm, nonlinear_residual_norm, forcing) < 0:
            raise ValueError("forcing residual inputs must be nonnegative")
        return linear_residual_norm <= forcing * nonlinear_residual_norm
