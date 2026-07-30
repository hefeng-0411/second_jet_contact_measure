"""Deterministic error-controlled packed ray quadrature."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ..geometry.contact_quadrature import gauss_legendre


@dataclass(frozen=True)
class PackedRayQuadrature:
    ray_offsets: torch.Tensor
    sample_depths: torch.Tensor
    sample_weights: torch.Tensor
    sample_positions_x: torch.Tensor
    sample_positions_y: torch.Tensor
    sample_positions_z: torch.Tensor
    error_estimates: torch.Tensor
    refinement_levels: torch.Tensor

    def validate(self, ray_count: int) -> None:
        if self.ray_offsets.shape != (ray_count + 1,):
            raise ValueError("packed ray offsets have an invalid shape")
        if self.ray_offsets.dtype != torch.int64:
            raise TypeError("packed ray offsets must be INT64")
        count = int(self.ray_offsets[-1])
        tensors = (
            self.sample_depths,
            self.sample_weights,
            self.sample_positions_x,
            self.sample_positions_y,
            self.sample_positions_z,
            self.error_estimates,
            self.refinement_levels,
        )
        if any(value.shape != (count,) for value in tensors):
            raise ValueError("packed ray arrays do not share one sample count")


def adaptive_ray_quadrature(
    integrand: Callable[[torch.Tensor, int], torch.Tensor],
    centers: torch.Tensor,
    directions: torch.Tensor,
    intervals: torch.Tensor,
    *,
    tolerance: float,
    max_levels: int,
    epsilon: float = 1.0e-8,
) -> PackedRayQuadrature:
    ray_count = centers.shape[0]
    if (
        centers.shape != (ray_count, 3)
        or directions.shape != (ray_count, 3)
        or intervals.shape != (ray_count, 2)
    ):
        raise ValueError("adaptive quadrature inputs have invalid shapes")
    if tolerance < 0 or max_levels < 0 or epsilon <= 0:
        raise ValueError("adaptive quadrature controls are invalid")
    nodes, weights = gauss_legendre(2, centers.device)
    offsets = [0]
    all_depths = []
    all_weights = []
    all_errors = []
    all_levels = []
    for ray in range(ray_count):
        lower = float(intervals[ray, 0])
        upper = float(intervals[ray, 1])
        if not lower < upper:
            raise ValueError("each ray interval must be strictly ordered")
        pending = [(lower, upper, 0)]
        accepted = []
        while pending:
            left, right, level = pending.pop(0)
            midpoint = 0.5 * (left + right)
            coarse_depth = 0.5 * (right - left) * nodes + midpoint
            coarse_weight = 0.5 * (right - left) * weights
            coarse = torch.sum(
                integrand(coarse_depth, ray).float() * coarse_weight
            )
            refined_values = []
            refined_weights = []
            refined_depths = []
            for sub_left, sub_right in ((left, midpoint), (midpoint, right)):
                sub_mid = 0.5 * (sub_left + sub_right)
                depth = 0.5 * (sub_right - sub_left) * nodes + sub_mid
                weight = 0.5 * (sub_right - sub_left) * weights
                refined_depths.append(depth)
                refined_weights.append(weight)
                refined_values.append(
                    torch.sum(integrand(depth, ray).float() * weight)
                )
            refined = sum(refined_values)
            error = float(
                torch.abs(refined - coarse) / (epsilon + torch.abs(refined))
            )
            if error > tolerance and level < max_levels:
                pending.insert(0, (midpoint, right, level + 1))
                pending.insert(0, (left, midpoint, level + 1))
            else:
                accepted.append(
                    (
                        torch.cat(refined_depths),
                        torch.cat(refined_weights),
                        error,
                        level,
                    )
                )
        accepted.sort(key=lambda value: float(value[0].min()))
        for depth, weight, error, level in accepted:
            all_depths.append(depth)
            all_weights.append(weight)
            all_errors.append(
                torch.full_like(depth, error, dtype=torch.float32)
            )
            all_levels.append(
                torch.full(
                    depth.shape,
                    level,
                    dtype=torch.int32,
                    device=depth.device,
                )
            )
        offsets.append(
            offsets[-1] + sum(value[0].numel() for value in accepted)
        )
    depths = torch.cat(all_depths).float().contiguous()
    packed_weights = torch.cat(all_weights).float().contiguous()
    ray_indices = torch.repeat_interleave(
        torch.arange(ray_count, device=centers.device),
        torch.diff(torch.tensor(offsets, device=centers.device)),
    )
    positions = (
        centers.index_select(0, ray_indices)
        + depths[:, None] * directions.index_select(0, ray_indices)
    )
    result = PackedRayQuadrature(
        torch.tensor(offsets, dtype=torch.int64, device=centers.device),
        depths,
        packed_weights,
        positions[:, 0].contiguous(),
        positions[:, 1].contiguous(),
        positions[:, 2].contiguous(),
        torch.cat(all_errors).contiguous(),
        torch.cat(all_levels).contiguous(),
    )
    result.validate(ray_count)
    return result
