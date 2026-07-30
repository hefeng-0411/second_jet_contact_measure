"""Metric-unit camera rays and exact normalization Jacobian actions."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..profiling.nvtx import profile_range
from ..errors import CoordinateChartError, TensorLayoutError


@dataclass(frozen=True)
class RayBundle:
    """FP32 metric-unit ray directions and camera centers."""

    centers: torch.Tensor
    directions: torch.Tensor
    q_normalized: torch.Tensor
    metric_norm: torch.Tensor

    @property
    def x(self) -> torch.Tensor:
        """Return contiguous SoA x direction."""
        return self.directions[..., 0].contiguous()

    @property
    def y(self) -> torch.Tensor:
        """Return contiguous SoA y direction."""
        return self.directions[..., 1].contiguous()

    @property
    def z(self) -> torch.Tensor:
        """Return contiguous SoA z direction."""
        return self.directions[..., 2].contiguous()


def pixel_centers(height: int, width: int, device: torch.device | str) -> torch.Tensor:
    """Return FP32 homogeneous pixel centers ``[H,W,3]``."""
    if height <= 0 or width <= 0:
        raise TensorLayoutError(
            f"field=image size; observed={(height, width)}; required invariant=positive"
        )
    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=torch.float32, device=device) + 0.5,
        torch.arange(width, dtype=torch.float32, device=device) + 0.5,
        indexing="ij",
    )
    return torch.stack((columns, rows, torch.ones_like(columns)), dim=-1).contiguous()


@profile_range("P1 ray lift")
def metric_normalized_rays(
    intrinsics: torch.Tensor,
    camera_to_world_cv: torch.Tensor,
    artifact_to_normalized: torch.Tensor,
    metric: torch.Tensor,
    height: int,
    width: int,
    epsilon: float = 1.0e-12,
) -> RayBundle:
    """Lift pixel centers to normalized-chart metric-unit FP32 rays.

    Inputs are ``K[V,3,3]``, artifact camera-to-world ``[V,4,4]``, affine
    ``[4,4]``, metric ``[3,3]``. Output directions are ``[V,H,W,3]``.
    """
    if intrinsics.dtype != torch.float32 or intrinsics.shape[-2:] != (3, 3):
        raise TensorLayoutError(
            f"tensor=intrinsics; observed shape={tuple(intrinsics.shape)}, dtype={intrinsics.dtype}; "
            "required invariant=FP32 [V,3,3]"
        )
    if camera_to_world_cv.shape != (intrinsics.shape[0], 4, 4):
        raise TensorLayoutError(
            f"tensor=camera_to_world; observed shape={tuple(camera_to_world_cv.shape)}; "
            f"required invariant={(intrinsics.shape[0], 4, 4)}"
        )
    if artifact_to_normalized.shape != (4, 4) or metric.shape != (3, 3):
        raise CoordinateChartError(
            f"field=chart tensors; observed={artifact_to_normalized.shape}/{metric.shape}; "
            "required invariant=[4,4]/[3,3]"
        )
    device = intrinsics.device
    pixels = pixel_centers(height, width, device)
    inverse_k = torch.linalg.inv(intrinsics)
    camera_q = torch.einsum("vij,hwj->vhwi", inverse_k, pixels)
    direction_linear = artifact_to_normalized[:3, :3].to(device)
    rotation = camera_to_world_cv[:, :3, :3].to(device)
    normalized_q = torch.einsum(
        "kl,vli,vhwi->vhwk", direction_linear, rotation, camera_q
    ).contiguous()
    metric_device = metric.to(device)
    squared = torch.einsum(
        "vhwk,kl,vhwl->vhw", normalized_q, metric_device, normalized_q
    )
    if not torch.isfinite(squared).all() or (squared < 0).any():
        raise CoordinateChartError(
            f"field=metric ray norm; observed min={squared.min().item()}, "
            f"finite={torch.isfinite(squared).all().item()}; required invariant=finite nonnegative"
        )
    norm = torch.sqrt(squared + epsilon)
    directions = (normalized_q / norm.unsqueeze(-1)).contiguous()
    centers_artifact = camera_to_world_cv[:, :3, 3]
    centers = (
        centers_artifact @ direction_linear.T + artifact_to_normalized[:3, 3].to(device)
    ).contiguous()
    return RayBundle(centers, directions, normalized_q, norm.contiguous())


def ray_jvp(
    q: torch.Tensor, metric: torch.Tensor, vector: torch.Tensor, epsilon: float = 1.0e-12
) -> torch.Tensor:
    """Apply exact ``d[q/(qᵀGq+eps)^1/2]/dq`` to ``vector``."""
    if q.shape != vector.shape or q.shape[-1] != 3:
        raise TensorLayoutError(
            f"tensor=q/vector; observed shapes={tuple(q.shape)}/{tuple(vector.shape)}; "
            "required invariant=equal [...,3]"
        )
    gq = torch.einsum("ij,...j->...i", metric.to(device=q.device, dtype=q.dtype), q)
    norm = torch.sqrt(torch.einsum("...i,...i->...", q, gq) + epsilon)
    projection = torch.einsum("...i,...i->...", gq, vector)
    return (
        vector / norm.unsqueeze(-1)
        - q * projection.unsqueeze(-1) / norm.pow(3).unsqueeze(-1)
    ).contiguous()


def ray_vjp(
    q: torch.Tensor, metric: torch.Tensor, cotangent: torch.Tensor, epsilon: float = 1.0e-12
) -> torch.Tensor:
    """Apply the transpose exact normalization Jacobian to ``cotangent``."""
    if q.shape != cotangent.shape or q.shape[-1] != 3:
        raise TensorLayoutError(
            f"tensor=q/cotangent; observed shapes={tuple(q.shape)}/{tuple(cotangent.shape)}; "
            "required invariant=equal [...,3]"
        )
    gq = torch.einsum("ij,...j->...i", metric.to(device=q.device, dtype=q.dtype), q)
    norm = torch.sqrt(torch.einsum("...i,...i->...", q, gq) + epsilon)
    projection = torch.einsum("...i,...i->...", q, cotangent)
    return (
        cotangent / norm.unsqueeze(-1)
        - gq * projection.unsqueeze(-1) / norm.pow(3).unsqueeze(-1)
    ).contiguous()
