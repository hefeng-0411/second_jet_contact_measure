"""Analytical camera conversion into the anisotropic normalized chart."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..data.transforms import TransformBank
from ..errors import CameraConventionError
from .coordinate_chart import CoordinateChart


@dataclass(frozen=True)
class NormalizedCameras:
    """Camera-to-world transforms and centers in artifact and normalized charts."""

    camera_to_world_artifact_cv: torch.Tensor
    camera_to_world_normalized_cv: torch.Tensor
    centers_normalized: torch.Tensor
    intrinsics: torch.Tensor


def invert_rigid(transform: torch.Tensor, tolerance: float = 1.0e-5) -> torch.Tensor:
    """Analytically invert rigid world-to-camera matrices ``[...,4,4]``."""
    if transform.shape[-2:] != (4, 4) or transform.dtype != torch.float32:
        raise CameraConventionError(
            f"field=rigid transform; observed shape={tuple(transform.shape)}, dtype={transform.dtype}; "
            "required invariant=FP32 [...,4,4]"
        )
    rotation = transform[..., :3, :3]
    translation = transform[..., :3, 3]
    identity = torch.eye(3, dtype=torch.float32, device=transform.device)
    error = torch.linalg.matrix_norm(rotation.transpose(-1, -2) @ rotation - identity).max()
    determinant = torch.linalg.det(rotation)
    if error.item() > tolerance or (determinant <= 0).any():
        raise CameraConventionError(
            f"field=rigid transform; observed rotation residual={error.item()}, "
            f"minimum determinant={determinant.min().item()}; "
            f"required invariant=residual <= {tolerance} and positive determinant"
        )
    inverse = torch.zeros_like(transform)
    inverse[..., 3, 3] = 1.0
    inverse[..., :3, :3] = rotation.transpose(-1, -2)
    inverse[..., :3, 3] = -torch.einsum(
        "...ij,...j->...i", rotation.transpose(-1, -2), translation
    )
    return inverse.contiguous()


def normalize_cameras(bank: TransformBank, chart: CoordinateChart) -> NormalizedCameras:
    """Map stored artifact-world camera centers and axes through ``H_box``.

    Stored TRELLIS render cameras are produced after scene normalization and
    therefore already live in artifact world. The raw-object affine is recorded
    separately and is not applied a second time to camera positions.
    """
    cameras = bank.camera_to_world_cv
    affine = chart.artifact_to_normalized.to(cameras.device)
    normalized = torch.einsum(
        "ij,vjk->vik", affine, cameras
    ).contiguous()
    invalid = ~bank.camera_validity_mask.to(normalized.device)
    if invalid.any():
        normalized[invalid] = torch.eye(
            4, dtype=torch.float32, device=normalized.device
        )
    centers = normalized[:, :3, 3].contiguous()
    return NormalizedCameras(
        cameras.contiguous(),
        normalized,
        centers,
        bank.intrinsics.contiguous(),
    )
