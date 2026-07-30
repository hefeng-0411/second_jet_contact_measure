"""Exact normalized-chart to raw-artifact transformations."""

from __future__ import annotations

import torch


def normalized_to_raw_points(
    points: torch.Tensor,
    affine: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    inverse = torch.linalg.inv(affine.float())
    return torch.matmul(
        points.float() - offset.float(),
        inverse.transpose(0, 1),
    )


def normalized_to_raw_covariances(
    covariance: torch.Tensor,
    affine: torch.Tensor,
) -> torch.Tensor:
    inverse = torch.linalg.inv(affine.float())
    return inverse @ covariance.float() @ inverse.transpose(-1, -2)


def normalized_to_raw_normals(
    normals: torch.Tensor,
    affine: torch.Tensor,
) -> torch.Tensor:
    inverse = torch.linalg.inv(affine.float())
    transform = torch.linalg.inv(inverse).transpose(0, 1)
    transformed = torch.matmul(
        normals.float(),
        transform.transpose(0, 1),
    )
    return transformed / torch.clamp(
        torch.linalg.vector_norm(transformed, dim=-1, keepdim=True),
        min=1.0e-12,
    )
