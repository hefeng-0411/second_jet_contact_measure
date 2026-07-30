"""Numerical and layout configuration shared by A6000 and A100."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeConfig:
    """Protocol 1 numerical settings with no implicit device selection."""

    device: str
    expected_full_views: int = 150
    expected_conditioning_views: int = 24
    direction_epsilon: float = 1.0e-12
    rotation_tolerance: float = 1.0e-5
    homogeneous_tolerance: float = 1.0e-7
    ray_consistency_sigma: float = 0.05
    quadrature_order: int = 8
    sigma_min: float = 0.01
    sigma_max: float = 0.25
    confidence_lambda: float = 8.0
    depth_reliable_threshold: float = 0.5
    prior_support: float = 0.25
    prior_epsilon: float = 1.0e-8
    global_seed: int = 0
    image_slab_size: int = 8
    contact_ray_chunk_size: int = 4096
    allow_tf32: bool = False

    def validate(self) -> None:
        """Validate scalar domains; raises ``ValueError`` before tensor allocation."""
        if not self.device:
            raise ValueError("device must be explicit")
        if self.expected_full_views <= 0:
            raise ValueError("expected_full_views must be positive")
        if self.expected_conditioning_views <= 0:
            raise ValueError("expected_conditioning_views must be positive")
        if self.direction_epsilon <= 0 or self.prior_epsilon <= 0:
            raise ValueError("normalization epsilons must be positive")
        if self.quadrature_order < 2:
            raise ValueError("quadrature_order must be at least two")
        if not 0.0 <= self.depth_reliable_threshold <= 1.0:
            raise ValueError("depth_reliable_threshold must lie in [0, 1]")
        if not 0.0 < self.sigma_min <= self.sigma_max:
            raise ValueError("sigma bounds must satisfy 0 < min <= max")
        if self.image_slab_size <= 0:
            raise ValueError("image_slab_size must be positive")
        if self.contact_ray_chunk_size <= 0:
            raise ValueError("contact_ray_chunk_size must be positive")
