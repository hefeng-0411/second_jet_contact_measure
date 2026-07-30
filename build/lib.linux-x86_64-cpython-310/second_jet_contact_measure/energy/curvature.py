"""Curvature-core regularization."""

from __future__ import annotations

import torch

from ..solver.structured_state import StructuredState


def curvature_energy(state: StructuredState) -> torch.Tensor:
    _, r2, r3 = state.layout.ranks
    values = state.gb[:, :, :r2, :r3]
    degree_weight = 1.0 + torch.arange(
        values.shape[1], dtype=values.dtype, device=values.device
    )
    magnitude = (degree_weight[None, :, None, None] * values.square()).mean()
    variation = (values[:, 1:] - values[:, :-1]).square().mean()
    return magnitude + variation
