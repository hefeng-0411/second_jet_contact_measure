"""Numerical configuration for local Protocol 3 implicit evolution."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol3Config:
    """Deterministic energy, operator, Newton, and Krylov parameters."""

    time_step: float = 1.0e-2
    gonzalez_epsilon: float = 1.0e-12
    energy_tolerance: float = 1.0e-6
    metric_epsilon: float = 1.0e-4
    operator_epsilon_l: float = 1.0e-3
    operator_epsilon_m: float = 1.0e-4
    skew_scale: float = 0.05
    lower_scale: float = 0.03
    diagonal_raw: float = -1.5
    newton_tolerance: float = 1.0e-6
    newton_max_iterations: int = 10
    line_search_levels: int = 8
    gmres_tolerance: float = 1.0e-7
    gmres_restart: int = 20
    gmres_max_iterations: int = 80
    spatial_tile: tuple[int, int, int] = (4, 4, 4)
    deterministic: bool = True

    def validate(self) -> None:
        positive = (
            self.time_step,
            self.gonzalez_epsilon,
            self.energy_tolerance,
            self.metric_epsilon,
            self.operator_epsilon_l,
            self.operator_epsilon_m,
            self.newton_tolerance,
            self.gmres_tolerance,
        )
        if any(value <= 0 for value in positive):
            raise ValueError("Protocol 3 positive thresholds must be positive")
        if self.newton_max_iterations <= 0 or self.gmres_max_iterations <= 0:
            raise ValueError("solver iteration limits must be positive")
        if self.gmres_restart <= 0 or self.line_search_levels < 0:
            raise ValueError("GMRES restart and line-search levels are invalid")
        if len(self.spatial_tile) != 3 or any(size <= 0 for size in self.spatial_tile):
            raise ValueError("spatial_tile must contain three positive dimensions")
