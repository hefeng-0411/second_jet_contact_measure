"""Metric-normalized conditional normal, curvature, and appearance moments."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .spatial_marginal import MarginalMoments


@dataclass(frozen=True)
class ConditionalMoments:
    mass: torch.Tensor
    normal: torch.Tensor
    curvature: torch.Tensor
    appearance: torch.Tensor


def conditional_moments(
    moments: MarginalMoments,
    metric: torch.Tensor,
    *,
    normal_epsilon: float = 1.0e-12,
    mass_epsilon: float = 1.0e-12,
) -> ConditionalMoments:
    if moments.normal.shape[-1] != 3:
        raise ValueError("normal moments require three components")
    count = moments.mass.shape[0]
    if metric.shape == (3, 3):
        metric = metric[None].expand(count, 3, 3)
    if metric.shape != (count, 3, 3):
        raise ValueError("metric must have shape [3,3] or [M,3,3]")
    metric_normal = torch.einsum("mij,mj->mi", metric, moments.normal)
    norm = torch.sqrt(
        torch.clamp(
            torch.einsum("mi,mi->m", moments.normal, metric_normal),
            min=0,
        )
        + normal_epsilon
    )
    normal = moments.normal / norm[:, None]
    mass = moments.mass
    appearance = moments.appearance / (
        mass.reshape((count,) + (1,) * (moments.appearance.ndim - 1)) + mass_epsilon
    )
    curvature = moments.curvature / (
        mass.reshape((count,) + (1,) * (moments.curvature.ndim - 1)) + mass_epsilon
    )
    if curvature.shape[-2:] != (3, 3):
        raise ValueError("curvature moments must have final shape [3,3]")
    metric_adjoint = torch.linalg.solve(
        metric,
        curvature.transpose(-1, -2) @ metric,
    )
    symmetric = 0.5 * (curvature + metric_adjoint)
    identity = torch.eye(3, device=mass.device, dtype=mass.dtype)[None]
    projector = identity - normal[:, :, None] * metric_normal[:, None, :] / norm[:, None, None]
    tangent = projector @ symmetric @ projector
    return ConditionalMoments(
        mass,
        normal.contiguous(),
        tangent.contiguous(),
        appearance.contiguous(),
    )
