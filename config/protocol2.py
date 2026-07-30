"""Typed numerical configuration for Protocol 2 contact-measure initialization."""

from __future__ import annotations

from dataclasses import dataclass


def _basis_count(total_degree: int) -> int:
    return (total_degree + 1) * (total_degree + 2) // 2


@dataclass(frozen=True)
class Protocol2Config:
    """Dimensions and numerical thresholds for the initial tensor-ring state."""

    lattice_shape: tuple[int, int, int] = (32, 32, 32)
    normal_degree: int = 3
    curvature_degree: int = 3
    appearance_dimension: int = 16
    ranks: tuple[int, int, int] = (16, 16, 16)
    contact_feature_dimension: int = 64
    anchor_feature_dimension: int = 8
    metric_determinant_epsilon: float = 1.0e-10
    normal_epsilon: float = 1.0e-12
    reliability_epsilon: float = 1.0e-8
    moment_epsilon: float = 1.0e-8
    anchor_support: float = 0.25
    foreground_threshold: float = 1.0e-4
    density_log_min: float = -20.0
    density_log_max: float = 20.0
    deterministic: bool = True
    global_seed: int = 0

    @property
    def spatial_dimension(self) -> int:
        return self.lattice_shape[0] * self.lattice_shape[1] * self.lattice_shape[2]

    @property
    def normal_dimension(self) -> int:
        return (self.normal_degree + 1) ** 2

    @property
    def curvature_dimension(self) -> int:
        return _basis_count(self.curvature_degree)

    def validate(self) -> None:
        if len(self.lattice_shape) != 3 or any(size < 4 for size in self.lattice_shape):
            raise ValueError("lattice_shape must contain three dimensions of size at least four")
        if self.normal_degree < 0 or self.curvature_degree < 0:
            raise ValueError("basis degrees must be nonnegative")
        if self.appearance_dimension <= 0:
            raise ValueError("appearance_dimension must be positive")
        if len(self.ranks) != 3 or any(rank <= 0 for rank in self.ranks):
            raise ValueError("ranks must contain three positive values")
        if self.contact_feature_dimension <= 0 or self.anchor_feature_dimension <= 0:
            raise ValueError("feature dimensions must be positive")
        if (
            self.metric_determinant_epsilon <= 0
            or self.normal_epsilon <= 0
            or self.reliability_epsilon <= 0
            or self.moment_epsilon <= 0
        ):
            raise ValueError("all numerical epsilons must be positive")
        if self.anchor_support <= 0:
            raise ValueError("anchor_support must be positive")
        if self.density_log_min >= self.density_log_max:
            raise ValueError("density log bounds must be strictly ordered")
