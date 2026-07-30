"""Numerical validation of the exact metric ray Jacobian."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .rays import ray_jvp


@dataclass(frozen=True)
class JacobianCheck:
    """Finite-difference residual and denominator-scaled relative error."""

    absolute: float
    relative: float


def check_ray_jvp(
    q: torch.Tensor,
    metric: torch.Tensor,
    vector: torch.Tensor,
    *,
    epsilon: float = 1.0e-12,
    step: float = 1.0e-3,
) -> JacobianCheck:
    """Compare analytic and centered finite-difference JVPs in FP64."""
    q64 = q.double()
    metric64 = metric.double()
    vector64 = vector.double()

    def normalize(value: torch.Tensor) -> torch.Tensor:
        norm = torch.sqrt(torch.einsum("...i,ij,...j->...", value, metric64, value) + epsilon)
        return value / norm.unsqueeze(-1)

    finite_difference = (
        normalize(q64 + step * vector64) - normalize(q64 - step * vector64)
    ) / (2.0 * step)
    analytic = ray_jvp(q64, metric64, vector64, epsilon)
    absolute = torch.linalg.vector_norm(analytic - finite_difference).item()
    relative = absolute / (1.0 + torch.linalg.vector_norm(finite_difference).item())
    return JacobianCheck(absolute, relative)
