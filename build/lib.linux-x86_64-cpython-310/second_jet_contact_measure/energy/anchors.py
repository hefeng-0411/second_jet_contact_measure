"""Feature and sparse-structure anchor attachment energies."""

from __future__ import annotations

import torch

from ..errors import TensorLayoutError
from ..solver.structured_state import StructuredState


def anchor_energy(
    state: StructuredState,
    target: torch.Tensor | None,
    validity_mask: torch.Tensor | None,
) -> torch.Tensor:
    if target is None:
        return torch.zeros((), device=state.device, dtype=torch.float32)
    r1 = state.layout.ranks[0]
    values = state.gx[..., :r1]
    target_value = target.to(device=state.device, dtype=values.dtype)
    if target_value.shape != values.shape:
        raise TensorLayoutError("anchor target must match logical Gx")
    if validity_mask is None:
        mask = torch.ones(values.shape[:-1], device=state.device, dtype=values.dtype)
    else:
        if validity_mask.shape != values.shape[:-1]:
            raise TensorLayoutError("anchor validity must match Gx spatial sites")
        mask = validity_mask.to(device=state.device, dtype=values.dtype)
    denominator = torch.clamp(mask.sum() * r1, min=1.0)
    return ((values - target_value).square() * mask[..., None]).sum() / denominator
