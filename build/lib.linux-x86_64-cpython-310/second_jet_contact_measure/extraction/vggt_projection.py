"""Ray-weighted VGGT depth, point, confidence, and normal maps."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class VGGTProjection:
    depth: torch.Tensor
    points: torch.Tensor
    confidence: torch.Tensor
    normals: torch.Tensor


def project_vggt(
    ray_depths: torch.Tensor,
    ray_weights: torch.Tensor,
    camera_centers: torch.Tensor,
    ray_directions: torch.Tensor,
    contact_normals: torch.Tensor,
    metric: torch.Tensor,
    *,
    depth_epsilon: float = 1.0e-12,
    normal_epsilon: float = 1.0e-12,
) -> VGGTProjection:
    if ray_depths.shape != ray_weights.shape:
        raise ValueError("ray depth and weight shapes differ")
    if ray_depths.ndim != 5:
        raise ValueError("ray quadrature must have shape [B,V,H,W,Q]")
    if ray_directions.shape != ray_depths.shape[:-1] + (3,):
        raise ValueError("ray directions must have shape [B,V,H,W,3]")
    if contact_normals.shape != ray_depths.shape + (3,):
        raise ValueError("contact normals must have shape [B,V,H,W,Q,3]")
    support = ray_weights.sum(dim=-1)
    depth = (ray_weights * ray_depths).sum(dim=-1) / (support + depth_epsilon)
    centers = camera_centers[:, :, None, None, :]
    points = centers + depth.unsqueeze(-1) * ray_directions
    confidence = 1 - torch.exp(-support)
    normal_moment = (ray_weights.unsqueeze(-1) * contact_normals).sum(dim=-2)
    if metric.shape == (3, 3):
        metric_value = metric
    else:
        metric_value = metric[:, None, None, None]
    metric_normal = torch.matmul(
        metric_value,
        normal_moment.unsqueeze(-1),
    ).squeeze(-1)
    normal_norm = torch.sqrt(
        torch.clamp(
            (normal_moment * metric_normal).sum(dim=-1),
            min=0,
        )
        + normal_epsilon
    )
    normals = normal_moment / normal_norm.unsqueeze(-1)
    return VGGTProjection(
        depth.float().contiguous(),
        points.float().contiguous(),
        confidence.float().contiguous(),
        normals.float().contiguous(),
    )
