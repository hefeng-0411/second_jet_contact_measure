"""Structured-latent anchor projection."""

from __future__ import annotations

import torch

from .feature_anchors import AnchorSet, project_feature_anchors


def project_structure_anchors(
    positions_normalized: torch.Tensor,
    latent_values: torch.Tensor,
    projection: torch.Tensor,
    weight_vector: torch.Tensor,
    weight_bias: torch.Tensor,
    validity_mask: torch.Tensor | None = None,
) -> AnchorSet:
    """Apply the Protocol 2 structured-latent projection and weight equation."""
    return project_feature_anchors(
        positions_normalized,
        latent_values,
        projection,
        weight_vector,
        weight_bias,
        validity_mask,
    )
