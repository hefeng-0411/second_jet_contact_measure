"""Explicit projection and nonnegative weighting of feature anchors."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from ..errors import TensorLayoutError


@dataclass(frozen=True)
class AnchorSet:
    """Normalized anchor positions, projected features, and scalar weights."""

    positions: torch.Tensor
    features: torch.Tensor
    weights: torch.Tensor
    validity_mask: torch.Tensor


def project_feature_anchors(
    positions_normalized: torch.Tensor,
    values: torch.Tensor,
    projection: torch.Tensor,
    weight_vector: torch.Tensor,
    weight_bias: torch.Tensor,
    validity_mask: torch.Tensor | None = None,
) -> AnchorSet:
    """Apply explicit ``F W`` features and ``softplus(Fw+b)`` weights."""
    if positions_normalized.ndim != 2 or positions_normalized.shape[1] != 3:
        raise TensorLayoutError("feature anchor positions must be [M,3]")
    if values.ndim != 2 or values.shape[0] != positions_normalized.shape[0]:
        raise TensorLayoutError("feature anchor values must be [M,C]")
    channels = values.shape[1]
    if projection.ndim != 2 or projection.shape[0] > channels:
        raise TensorLayoutError("feature projection must be [C_used,D]")
    if weight_vector.ndim != 1 or weight_vector.shape[0] > channels:
        raise TensorLayoutError("feature weight vector must be [C_used]")
    if weight_bias.numel() != 1:
        raise TensorLayoutError("feature weight bias must be scalar")
    source = values.float()
    projected = source[:, : projection.shape[0]] @ projection.float()
    weights = functional.softplus(
        source[:, : weight_vector.shape[0]] @ weight_vector.float()
        + weight_bias.float()
    )
    valid = torch.isfinite(positions_normalized).all(dim=1)
    valid = valid & torch.isfinite(projected).all(dim=1) & torch.isfinite(weights)
    if validity_mask is not None:
        if validity_mask.shape != (values.shape[0],):
            raise TensorLayoutError("feature anchor validity must be [M]")
        valid = valid & validity_mask.to(device=valid.device, dtype=torch.bool)
    return AnchorSet(
        torch.where(
            valid[:, None],
            positions_normalized.float(),
            torch.zeros_like(positions_normalized.float()),
        ).contiguous(),
        torch.where(
            valid[:, None], projected, torch.zeros_like(projected)
        ).contiguous(),
        torch.where(valid, weights, torch.zeros_like(weights)).contiguous(),
        valid.contiguous(),
    )
