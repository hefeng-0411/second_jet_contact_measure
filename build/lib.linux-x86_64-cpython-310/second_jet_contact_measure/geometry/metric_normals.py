"""Pullback-metric unit normals and exact normalization differentials."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..errors import TensorLayoutError


@dataclass(frozen=True)
class MetricNormals:
    """First fundamental form and metric-unit normal field."""

    normals: torch.Tensor
    covariant_normals: torch.Tensor
    first_form: torch.Tensor
    determinant: torch.Tensor
    validity_mask: torch.Tensor


def broadcast_metric(metric: torch.Tensor, vectors: torch.Tensor) -> torch.Tensor:
    """Broadcast ``[...,3,3]`` over the leading dimensions of ``[...,3]``."""
    if metric.shape[-2:] != (3, 3) or vectors.shape[-1] != 3:
        raise TensorLayoutError(
            f"tensor=metric/vectors; observed shapes={tuple(metric.shape)}/"
            f"{tuple(vectors.shape)}; required [...,3,3]/[...,3]"
        )
    expanded = metric.to(device=vectors.device, dtype=vectors.dtype)
    if expanded.ndim == 2:
        expanded = expanded.reshape((1,) * (vectors.ndim - 1) + (3, 3))
    while expanded.ndim < vectors.ndim + 1:
        expanded = expanded.unsqueeze(1)
    try:
        return expanded.expand(vectors.shape[:-1] + (3, 3))
    except RuntimeError as exc:
        raise TensorLayoutError(
            f"tensor=metric; observed shape={tuple(metric.shape)}; "
            f"required broadcastable over {tuple(vectors.shape[:-1])}"
        ) from exc


def metric_inner(left: torch.Tensor, right: torch.Tensor, metric: torch.Tensor) -> torch.Tensor:
    if left.shape != right.shape or left.shape[-1] != 3:
        raise TensorLayoutError(
            f"tensor=metric vectors; observed={tuple(left.shape)}/{tuple(right.shape)}; "
            "required equal [...,3]"
        )
    expanded = broadcast_metric(metric, left)
    return torch.einsum("...i,...ij,...j->...", left.float(), expanded, right.float())


def metric_normals(
    tangent_u: torch.Tensor,
    tangent_v: torch.Tensor,
    metric: torch.Tensor,
    *,
    validity_mask: torch.Tensor | None = None,
    determinant_epsilon: float = 1.0e-10,
    normal_epsilon: float = 1.0e-12,
) -> MetricNormals:
    """Compute ``n=G^-1(tu×tv)/sqrt(z^T G z + epsilon)``."""
    if tangent_u.shape != tangent_v.shape or tangent_u.shape[-1] != 3:
        raise TensorLayoutError(
            f"tensor=tangents; observed={tuple(tangent_u.shape)}/{tuple(tangent_v.shape)}; "
            "required equal [...,3]"
        )
    if determinant_epsilon <= 0 or normal_epsilon <= 0:
        raise ValueError("metric-normal epsilons must be positive")
    tu = tangent_u.float()
    tv = tangent_v.float()
    expanded_metric = broadcast_metric(metric, tu)
    guu = torch.einsum("...i,...ij,...j->...", tu, expanded_metric, tu)
    guv = torch.einsum("...i,...ij,...j->...", tu, expanded_metric, tv)
    gvv = torch.einsum("...i,...ij,...j->...", tv, expanded_metric, tv)
    first_form = torch.stack(
        (torch.stack((guu, guv), dim=-1), torch.stack((guv, gvv), dim=-1)),
        dim=-2,
    )
    determinant = guu * gvv - guv.square()
    cross = torch.linalg.cross(tu, tv, dim=-1)
    z = torch.linalg.solve(expanded_metric, cross.unsqueeze(-1)).squeeze(-1)
    squared_norm = torch.einsum(
        "...i,...ij,...j->...", z, expanded_metric, z
    )
    denominator = torch.sqrt(torch.clamp_min(squared_norm, 0.0) + normal_epsilon)
    normals = z / denominator[..., None]
    valid = (
        (determinant > determinant_epsilon)
        & torch.isfinite(first_form).all(dim=(-2, -1))
        & torch.isfinite(normals).all(dim=-1)
    )
    if validity_mask is not None:
        valid = valid & validity_mask.to(device=valid.device, dtype=torch.bool)
    normals = torch.where(valid[..., None], normals, torch.zeros_like(normals))
    covariant = torch.einsum("...ij,...j->...i", expanded_metric, normals)
    return MetricNormals(
        normals.contiguous(),
        covariant.contiguous(),
        first_form.contiguous(),
        determinant.contiguous(),
        valid.contiguous(),
    )


def metric_normal_jvp(
    z: torch.Tensor,
    metric: torch.Tensor,
    tangent: torch.Tensor,
    epsilon: float = 1.0e-12,
) -> torch.Tensor:
    """Apply the exact normal-normalization Jacobian to ``tangent``."""
    if z.shape != tangent.shape or z.shape[-1] != 3:
        raise TensorLayoutError("z and tangent must have equal [...,3] shapes")
    expanded = broadcast_metric(metric, z)
    gz = torch.einsum("...ij,...j->...i", expanded, z)
    radius = torch.sqrt(
        torch.einsum("...i,...i->...", z, gz) + epsilon
    )
    projection = torch.einsum("...i,...i->...", gz, tangent)
    return (
        tangent / radius[..., None]
        - z * projection[..., None] / radius.pow(3)[..., None]
    ).contiguous()


def metric_normal_vjp(
    z: torch.Tensor,
    metric: torch.Tensor,
    cotangent: torch.Tensor,
    epsilon: float = 1.0e-12,
) -> torch.Tensor:
    """Apply the transpose exact normal-normalization Jacobian."""
    if z.shape != cotangent.shape or z.shape[-1] != 3:
        raise TensorLayoutError("z and cotangent must have equal [...,3] shapes")
    expanded = broadcast_metric(metric, z)
    gz = torch.einsum("...ij,...j->...i", expanded, z)
    radius = torch.sqrt(
        torch.einsum("...i,...i->...", z, gz) + epsilon
    )
    projection = torch.einsum("...i,...i->...", z, cotangent)
    return (
        cotangent / radius[..., None]
        - gz * projection[..., None] / radius.pow(3)[..., None]
    ).contiguous()
