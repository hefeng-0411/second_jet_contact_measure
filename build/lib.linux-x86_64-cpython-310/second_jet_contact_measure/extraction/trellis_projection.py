"""Fixed-map minimum-norm TRELLIS archive projection."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class TrellisProjection:
    feature_coordinates: torch.Tensor
    features: torch.Tensor
    structure_coordinates: torch.Tensor
    structure_latents: torch.Tensor
    feature_residual: float
    structure_residual: float


def deterministic_pseudoinverse(
    matrix: torch.Tensor,
    *,
    relative_threshold: float,
) -> torch.Tensor:
    if matrix.ndim != 2 or relative_threshold <= 0:
        raise ValueError("pseudoinverse requires a matrix and positive threshold")
    left, singular, right_h = torch.linalg.svd(
        matrix.float(),
        full_matrices=False,
    )
    cutoff = relative_threshold * singular.max()
    reciprocal = torch.where(
        singular > cutoff,
        singular.reciprocal(),
        torch.zeros_like(singular),
    )
    return (right_h.transpose(0, 1) * reciprocal) @ left.transpose(0, 1)


def project_trellis(
    coordinates: torch.Tensor,
    feature_anchors: torch.Tensor,
    structure_anchors: torch.Tensor,
    feature_map: torch.Tensor,
    structure_map: torch.Tensor,
    *,
    relative_svd_threshold: float = 1.0e-6,
) -> TrellisProjection:
    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError("TRELLIS coordinates must have shape [M,4]")
    feature_inverse = deterministic_pseudoinverse(
        feature_map,
        relative_threshold=relative_svd_threshold,
    )
    structure_inverse = deterministic_pseudoinverse(
        structure_map,
        relative_threshold=relative_svd_threshold,
    )
    features = feature_anchors.float() @ feature_inverse
    structure = structure_anchors.float() @ structure_inverse
    feature_reprojection = features @ feature_map.float()
    structure_reprojection = structure @ structure_map.float()
    feature_residual = float(
        torch.linalg.vector_norm(feature_reprojection - feature_anchors.float())
        / (1 + torch.linalg.vector_norm(feature_anchors.float()))
    )
    structure_residual = float(
        torch.linalg.vector_norm(structure_reprojection - structure_anchors.float())
        / (1 + torch.linalg.vector_norm(structure_anchors.float()))
    )
    return TrellisProjection(
        coordinates.to(torch.int32).contiguous(),
        features.to(torch.bfloat16).contiguous(),
        coordinates.to(torch.int32).contiguous(),
        structure.to(torch.bfloat16).contiguous(),
        feature_residual,
        structure_residual,
    )
