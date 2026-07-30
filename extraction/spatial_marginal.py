"""Blocked joint quadrature of the continuous tensor-ring density."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class MarginalMoments:
    mass: torch.Tensor
    normal: torch.Tensor
    curvature: torch.Tensor
    appearance: torch.Tensor


def integrate_spatial_marginal(
    spatial_points: torch.Tensor,
    normal_points: torch.Tensor,
    normal_weights: torch.Tensor,
    curvature_points: torch.Tensor,
    curvature_weights: torch.Tensor,
    appearance_points: torch.Tensor,
    appearance_weights: torch.Tensor,
    density: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        torch.Tensor,
    ],
    *,
    spatial_tile: int,
    normal_block: int,
    curvature_block: int,
    appearance_block: int,
) -> MarginalMoments:
    if spatial_points.ndim != 2 or spatial_points.shape[1] != 3:
        raise ValueError("spatial points must have shape [M,3]")
    if min(spatial_tile, normal_block, curvature_block, appearance_block) <= 0:
        raise ValueError("quadrature block sizes must be positive")
    if normal_points.shape[0] != normal_weights.numel():
        raise ValueError("normal quadrature points and weights differ")
    if curvature_points.shape[0] != curvature_weights.numel():
        raise ValueError("curvature quadrature points and weights differ")
    if appearance_points.shape[0] != appearance_weights.numel():
        raise ValueError("appearance quadrature points and weights differ")
    device = spatial_points.device
    count = spatial_points.shape[0]
    curvature_shape = curvature_points.shape[1:]
    appearance_shape = appearance_points.shape[1:]
    mass = torch.zeros(count, device=device, dtype=torch.float32)
    normal = torch.zeros((count, 3), device=device, dtype=torch.float32)
    curvature = torch.zeros(
        (count,) + curvature_shape,
        device=device,
        dtype=torch.float32,
    )
    appearance = torch.zeros(
        (count,) + appearance_shape,
        device=device,
        dtype=torch.float32,
    )
    for xs in range(0, count, spatial_tile):
        xe = min(count, xs + spatial_tile)
        local_mass = torch.zeros(xe - xs, device=device)
        local_normal = torch.zeros((xe - xs, 3), device=device)
        local_curvature = torch.zeros(
            (xe - xs,) + curvature_shape,
            device=device,
        )
        local_appearance = torch.zeros(
            (xe - xs,) + appearance_shape,
            device=device,
        )
        for ns in range(0, normal_points.shape[0], normal_block):
            ne = min(normal_points.shape[0], ns + normal_block)
            for bs in range(0, curvature_points.shape[0], curvature_block):
                be = min(curvature_points.shape[0], bs + curvature_block)
                for appearance_start in range(
                    0,
                    appearance_points.shape[0],
                    appearance_block,
                ):
                    appearance_end = min(
                        appearance_points.shape[0],
                        appearance_start + appearance_block,
                    )
                    values = density(
                        spatial_points[xs:xe],
                        normal_points[ns:ne],
                        curvature_points[bs:be],
                        appearance_points[appearance_start:appearance_end],
                    ).float()
                    required_shape = (
                        xe - xs,
                        ne - ns,
                        be - bs,
                        appearance_end - appearance_start,
                    )
                    if values.shape != required_shape:
                        raise ValueError(
                            f"density quadrature shape {tuple(values.shape)} "
                            f"does not match {required_shape}"
                        )
                    weights = (
                        normal_weights[ns:ne, None, None]
                        * curvature_weights[None, bs:be, None]
                        * appearance_weights[None, None, appearance_start:appearance_end]
                    ).to(device=device, dtype=torch.float32)
                    weighted = values * weights[None]
                    local_mass.add_(weighted.sum(dim=(1, 2, 3)))
                    local_normal.add_(
                        torch.einsum(
                            "xnba,nk->xk",
                            weighted,
                            normal_points[ns:ne].float(),
                        )
                    )
                    local_curvature.add_(
                        torch.einsum(
                            "xnba,bk->xk",
                            weighted,
                            curvature_points[bs:be].reshape(be - bs, -1).float(),
                        ).reshape((xe - xs,) + curvature_shape)
                    )
                    local_appearance.add_(
                        torch.einsum(
                            "xnba,ak->xk",
                            weighted,
                            appearance_points[
                                appearance_start:appearance_end
                            ].reshape(appearance_end - appearance_start, -1).float(),
                        ).reshape((xe - xs,) + appearance_shape)
                    )
        mass[xs:xe].copy_(local_mass)
        normal[xs:xe].copy_(local_normal)
        curvature[xs:xe].copy_(local_curvature)
        appearance[xs:xe].copy_(local_appearance)
    return MarginalMoments(mass, normal, curvature, appearance)
