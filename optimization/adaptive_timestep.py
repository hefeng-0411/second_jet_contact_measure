"""Energy-law-preserving deterministic timestep control."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TimestepDecision:
    current: float
    proposed: float
    reason: str
    energy_law_residual: float


@dataclass(frozen=True)
class AdaptiveTimestepController:
    minimum: float
    maximum: float
    growth: float = 1.25
    shrink: float = 0.5
    newton_low: int = 2
    newton_high: int = 6
    energy_law_tolerance: float = 1.0e-6
    residual_tolerance: float = 1.0e-6

    def __post_init__(self) -> None:
        if not 0 < self.minimum <= self.maximum:
            raise ValueError("timestep bounds are invalid")
        if self.growth <= 1 or not 0 < self.shrink < 1:
            raise ValueError("timestep growth and shrink factors are invalid")
        if self.newton_low < 0 or self.newton_high < self.newton_low:
            raise ValueError("Newton timestep thresholds are invalid")

    def decide(
        self,
        current: float,
        *,
        energy_before: float,
        energy_after: float,
        dissipation: float,
        residual_norm: float,
        newton_iterations: int,
        converged: bool,
    ) -> TimestepDecision:
        if not self.minimum <= current <= self.maximum:
            raise ValueError("current timestep is outside configured bounds")
        energy_delta = energy_after - energy_before
        predicted = -current * dissipation
        law = abs(energy_delta - predicted) / (
            1 + abs(energy_delta) + abs(predicted)
        )
        if (
            converged
            and newton_iterations <= self.newton_low
            and law < self.energy_law_tolerance
            and residual_norm < self.residual_tolerance
        ):
            proposed = min(self.maximum, self.growth * current)
            reason = "converged_low_cost"
        elif not converged or newton_iterations > self.newton_high:
            proposed = max(self.minimum, self.shrink * current)
            reason = "convergence_guard"
        else:
            proposed = current
            reason = "hold"
        return TimestepDecision(current, proposed, reason, law)
