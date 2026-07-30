"""Deterministic real spherical harmonics ordered by ``(l,m)``."""

from __future__ import annotations

import math

import torch

from ..errors import TensorLayoutError


def spherical_harmonic_order(max_degree: int) -> tuple[tuple[int, int], ...]:
    if max_degree < 0:
        raise ValueError("max_degree must be nonnegative")
    return tuple(
        (degree, order)
        for degree in range(max_degree + 1)
        for order in range(-degree, degree + 1)
    )


def _associated_legendre(
    degree: int, order: int, cosine: torch.Tensor
) -> torch.Tensor:
    p_mm = torch.ones_like(cosine)
    if order > 0:
        root = torch.sqrt(torch.clamp_min(1.0 - cosine.square(), 0.0))
        for index in range(1, order + 1):
            p_mm = -(2 * index - 1) * root * p_mm
    if degree == order:
        return p_mm
    p_m1m = (2 * order + 1) * cosine * p_mm
    if degree == order + 1:
        return p_m1m
    previous_previous = p_mm
    previous = p_m1m
    for current_degree in range(order + 2, degree + 1):
        current = (
            (2 * current_degree - 1) * cosine * previous
            - (current_degree + order - 1) * previous_previous
        ) / (current_degree - order)
        previous_previous = previous
        previous = current
    return previous


def real_spherical_harmonics(
    directions: torch.Tensor,
    max_degree: int,
    *,
    epsilon: float = 1.0e-12,
) -> torch.Tensor:
    """Evaluate orthonormal real harmonics with ``l`` then ``m=-l..l`` order."""
    if directions.shape[-1] != 3 or not directions.dtype.is_floating_point:
        raise TensorLayoutError(
            f"tensor=directions; observed shape={tuple(directions.shape)}, "
            f"dtype={directions.dtype}; required floating [...,3]"
        )
    if max_degree < 0:
        raise ValueError("max_degree must be nonnegative")
    source = directions.float()
    norm = torch.sqrt(source.square().sum(dim=-1) + epsilon)
    unit = source / norm[..., None]
    cosine = unit[..., 2].clamp(-1.0, 1.0)
    azimuth = torch.atan2(unit[..., 1], unit[..., 0])
    values: list[torch.Tensor] = []
    for degree, signed_order in spherical_harmonic_order(max_degree):
        order = abs(signed_order)
        normalization = math.sqrt(
            (2 * degree + 1)
            / (4.0 * math.pi)
            * math.factorial(degree - order)
            / math.factorial(degree + order)
        )
        legendre = _associated_legendre(degree, order, cosine)
        if signed_order < 0:
            value = (
                math.sqrt(2.0)
                * normalization
                * legendre
                * torch.sin(order * azimuth)
            )
        elif signed_order > 0:
            value = (
                math.sqrt(2.0)
                * normalization
                * legendre
                * torch.cos(order * azimuth)
            )
        else:
            value = normalization * legendre
        values.append(value)
    return torch.stack(values, dim=-1).contiguous()
