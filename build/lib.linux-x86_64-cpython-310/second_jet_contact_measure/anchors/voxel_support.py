"""Optional physical voxel support in the normalized chart."""

from __future__ import annotations

import torch

from ..errors import TensorLayoutError
from .feature_anchors import AnchorSet


def voxel_anchor_support(
    points_normalized: torch.Tensor | None,
    feature_dimension: int,
    *,
    physically_present: bool,
    metric: torch.Tensor | None = None,
) -> AnchorSet:
    """Construct deterministic local support only for physically present voxels."""
    if feature_dimension <= 0:
        raise ValueError("feature_dimension must be positive")
    if points_normalized is None or not physically_present:
        device = points_normalized.device if points_normalized is not None else "cpu"
        return AnchorSet(
            torch.empty((0, 3), dtype=torch.float32, device=device),
            torch.empty((0, feature_dimension), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((0,), dtype=torch.bool, device=device),
        )
    if points_normalized.ndim != 2 or points_normalized.shape[1] != 3:
        raise TensorLayoutError("voxel points must be [M,3]")
    points = points_normalized.float()
    if metric is None:
        radius = torch.sqrt(torch.clamp_min(points.square().sum(dim=1), 0.0))
    else:
        if metric.shape != (3, 3):
            raise TensorLayoutError("voxel metric must be [3,3]")
        radius = torch.sqrt(
            torch.clamp_min(
                torch.einsum("mi,ij,mj->m", points, metric.float(), points),
                0.0,
            )
        )
    logical = torch.cat(
        (
            torch.ones((points.shape[0], 1), dtype=torch.float32, device=points.device),
            points,
            points.square(),
            radius[:, None],
        ),
        dim=1,
    )
    features = torch.zeros(
        (points.shape[0], feature_dimension),
        dtype=torch.float32,
        device=points.device,
    )
    copied = min(feature_dimension, logical.shape[1])
    features[:, :copied] = logical[:, :copied]
    valid = torch.isfinite(points).all(dim=1)
    return AnchorSet(
        torch.where(valid[:, None], points, torch.zeros_like(points)).contiguous(),
        torch.where(valid[:, None], features, torch.zeros_like(features)).contiguous(),
        valid.float().contiguous(),
        valid.contiguous(),
    )
