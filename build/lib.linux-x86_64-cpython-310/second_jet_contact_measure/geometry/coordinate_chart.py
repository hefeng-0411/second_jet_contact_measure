"""Composition of raw-object, artifact-world, and normalized-box charts."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..data.bounding_box import BoundingBox
from ..errors import CoordinateChartError


@dataclass(frozen=True)
class CoordinateChart:
    """Explicit affine transforms and anisotropic pullback metric."""

    artifact_affine: torch.Tensor
    artifact_to_normalized: torch.Tensor
    raw_to_normalized: torch.Tensor
    metric: torch.Tensor
    metric_inverse: torch.Tensor
    volume_jacobian: torch.Tensor

    def raw_points_to_normalized(self, points: torch.Tensor) -> torch.Tensor:
        """Map raw-object floating points ``[...,3]`` to normalized coordinates."""
        return apply_affine(points, self.raw_to_normalized)

    def artifact_points_to_normalized(self, points: torch.Tensor) -> torch.Tensor:
        """Map artifact-world floating points ``[...,3]`` to normalized coordinates."""
        return apply_affine(points, self.artifact_to_normalized)


def apply_affine(points: torch.Tensor, affine: torch.Tensor) -> torch.Tensor:
    """Apply FP32 homogeneous affine ``[4,4]`` to floating points ``[...,3]``."""
    if points.shape[-1] != 3 or not points.dtype.is_floating_point:
        raise CoordinateChartError(
            f"field=points; observed shape={tuple(points.shape)}, dtype={points.dtype}; "
            "required invariant=floating [...,3]"
        )
    if affine.shape != (4, 4) or affine.dtype != torch.float32:
        raise CoordinateChartError(
            f"field=affine; observed shape={tuple(affine.shape)}, dtype={affine.dtype}; "
            "required invariant=FP32 [4,4]"
        )
    matrix = affine.to(points.device)
    return (points @ matrix[:3, :3].T + matrix[:3, 3]).contiguous()


def compose_coordinate_chart(
    artifact_affine: torch.Tensor, bounding_box: BoundingBox
) -> CoordinateChart:
    """Compose ``H_box H_artifact`` while retaining the box metric."""
    if artifact_affine.shape != (4, 4) or artifact_affine.dtype != torch.float32:
        raise CoordinateChartError(
            f"field=artifact_affine; observed shape={tuple(artifact_affine.shape)}, "
            f"dtype={artifact_affine.dtype}; required invariant=FP32 [4,4]"
        )
    raw_to_normalized = bounding_box.box_to_normalized @ artifact_affine
    return CoordinateChart(
        artifact_affine.contiguous(),
        bounding_box.box_to_normalized.contiguous(),
        raw_to_normalized.contiguous(),
        bounding_box.metric.contiguous(),
        bounding_box.metric_inverse.contiguous(),
        bounding_box.volume_jacobian.contiguous(),
    )
