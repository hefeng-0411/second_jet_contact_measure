"""Fixed-threshold lexicographic active-support selection."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ActiveSupport:
    coordinates: torch.Tensor
    flat_indices: torch.Tensor
    integrated_mass: torch.Tensor
    contact_confidence: torch.Tensor


def select_active_support(
    mass: torch.Tensor,
    contact_confidence: torch.Tensor,
    *,
    cell_volume: torch.Tensor | float,
    mass_threshold: float,
    confidence_threshold: float,
) -> ActiveSupport:
    if mass.ndim != 4:
        raise ValueError("mass lattice must have shape [B,Z,Y,X]")
    if contact_confidence.shape != mass.shape:
        raise ValueError("contact confidence shape must match mass")
    if mass_threshold < 0 or confidence_threshold < 0:
        raise ValueError("active-support thresholds must be nonnegative")
    integrated = mass * torch.as_tensor(
        cell_volume,
        device=mass.device,
        dtype=mass.dtype,
    )
    mask = (integrated >= mass_threshold) & (
        contact_confidence >= confidence_threshold
    )
    coordinates = torch.nonzero(mask, as_tuple=False).to(torch.int32)
    if coordinates.numel():
        b, z, y, x = mass.shape
        keys = (
            coordinates[:, 0].long() * (z * y * x)
            + coordinates[:, 1].long() * (y * x)
            + coordinates[:, 2].long() * x
            + coordinates[:, 3].long()
        )
        order = torch.argsort(keys, stable=True)
        coordinates = coordinates[order]
        keys = keys[order]
    else:
        keys = torch.empty(0, dtype=torch.int64, device=mass.device)
    index = tuple(coordinates.long().unbind(dim=1)) if coordinates.numel() else None
    selected_mass = integrated[index] if index is not None else integrated.new_empty(0)
    selected_confidence = (
        contact_confidence[index]
        if index is not None
        else contact_confidence.new_empty(0)
    )
    return ActiveSupport(
        coordinates.contiguous(),
        keys.contiguous(),
        selected_mass.contiguous(),
        selected_confidence.contiguous(),
    )
