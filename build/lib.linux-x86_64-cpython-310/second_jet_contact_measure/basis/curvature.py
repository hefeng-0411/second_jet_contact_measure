"""Polynomial basis over mean and Gaussian curvature invariants."""

from __future__ import annotations

import torch

from ..errors import TensorLayoutError


def curvature_basis_order(total_degree: int) -> tuple[tuple[int, int], ...]:
    """Return deterministic ``(H power,K power)`` total-degree order."""
    if total_degree < 0:
        raise ValueError("total_degree must be nonnegative")
    return tuple(
        (h_power, degree - h_power)
        for degree in range(total_degree + 1)
        for h_power in range(degree, -1, -1)
    )


def curvature_basis(
    mean_curvature: torch.Tensor,
    gaussian_curvature: torch.Tensor,
    total_degree: int,
) -> torch.Tensor:
    """Evaluate all ``H^p K^q`` with ``p+q <= total_degree``."""
    if (
        mean_curvature.shape != gaussian_curvature.shape
        or not mean_curvature.dtype.is_floating_point
        or not gaussian_curvature.dtype.is_floating_point
    ):
        raise TensorLayoutError(
            f"tensor=curvature invariants; observed shapes={tuple(mean_curvature.shape)}/"
            f"{tuple(gaussian_curvature.shape)}; required equal floating shapes"
        )
    h = mean_curvature.float()
    k = gaussian_curvature.float()
    return torch.stack(
        [h.pow(h_power) * k.pow(k_power) for h_power, k_power in curvature_basis_order(total_degree)],
        dim=-1,
    ).contiguous()
