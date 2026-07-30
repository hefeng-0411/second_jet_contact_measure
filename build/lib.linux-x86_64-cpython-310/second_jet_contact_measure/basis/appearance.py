"""Deterministic smooth appearance coordinates without an asset decoder."""

from __future__ import annotations

import torch

from ..errors import TensorLayoutError


def appearance_basis(appearance: torch.Tensor, dimension: int) -> torch.Tensor:
    """Return constant plus channel-cycled powers of bounded appearance values."""
    if (
        appearance.ndim < 1
        or appearance.shape[-1] <= 0
        or not appearance.dtype.is_floating_point
    ):
        raise TensorLayoutError(
            f"tensor=appearance; observed shape={tuple(appearance.shape)}, "
            f"dtype={appearance.dtype}; required floating [...,C]"
        )
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    bounded = torch.tanh(appearance.float())
    channels = bounded.shape[-1]
    values = [torch.ones_like(bounded[..., 0])]
    for basis_index in range(1, dimension):
        source_index = (basis_index - 1) % channels
        degree = 1 + (basis_index - 1) // channels
        values.append(bounded[..., source_index].pow(degree))
    return torch.stack(values, dim=-1).contiguous()
