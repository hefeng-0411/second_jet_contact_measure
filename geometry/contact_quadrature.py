"""Deterministic prior-grounded depth and ray-contact quadrature."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from ..errors import CoordinateChartError, TensorLayoutError


@dataclass(frozen=True)
class ContactGeometry:
    """SoA ray-contact depths, positions, and quadrature weights."""

    depths: torch.Tensor
    positions_x: torch.Tensor
    positions_y: torch.Tensor
    positions_z: torch.Tensor
    weights: torch.Tensor


def gauss_legendre(order: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """Construct deterministic FP32 Gauss-Legendre nodes and weights on ``[-1,1]``."""
    if order < 2:
        raise ValueError("Gauss-Legendre order must be at least two")
    index = torch.arange(1, order, dtype=torch.float64, device=device)
    off_diagonal = index / torch.sqrt(4.0 * index.square() - 1.0)
    jacobi = torch.zeros((order, order), dtype=torch.float64, device=device)
    jacobi[torch.arange(order - 1), torch.arange(1, order)] = off_diagonal
    jacobi[torch.arange(1, order), torch.arange(order - 1)] = off_diagonal
    nodes, eigenvectors = torch.linalg.eigh(jacobi)
    weights = 2.0 * eigenvectors[0].square()
    return nodes.float().contiguous(), weights.float().contiguous()


def compact_kernel(distance: torch.Tensor, support: float) -> torch.Tensor:
    """Evaluate the nonnegative compact Wendland C2 radial kernel."""
    if support <= 0:
        raise ValueError("kernel support must be positive")
    ratio = distance / support
    remaining = torch.clamp(1.0 - ratio, min=0.0)
    return (remaining.pow(4) * (4.0 * ratio + 1.0)).contiguous()


def sparse_anchor_weights(
    latent_values: torch.Tensor, projection: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Apply the explicit latent projection and softplus prior weight."""
    if latent_values.ndim != 2 or projection.ndim != 1:
        raise TensorLayoutError(
            f"field=latent projection; observed shapes={tuple(latent_values.shape)}/"
            f"{tuple(projection.shape)}; required invariant=[M,C]/[C]"
        )
    if projection.shape[0] > latent_values.shape[1] or bias.numel() != 1:
        raise TensorLayoutError(
            f"field=latent projection; observed C/bias={projection.shape[0]}/{bias.numel()}; "
            f"required invariant=C <= {latent_values.shape[1]} and scalar bias"
        )
    score = latent_values[:, : projection.shape[0]].float() @ projection.float()
    return functional.softplus(score + bias.float()).contiguous()


def prior_density(
    query: torch.Tensor,
    anchors: torch.Tensor,
    anchor_weights: torch.Tensor,
    metric: torch.Tensor,
    support: float,
) -> torch.Tensor:
    """Evaluate a metric compact-anchor density at FP32 ``[Q,3]`` points."""
    if query.ndim != 2 or query.shape[1] != 3 or anchors.ndim != 2 or anchors.shape[1] != 3:
        raise TensorLayoutError(
            f"field=prior points; observed shapes={tuple(query.shape)}/{tuple(anchors.shape)}; "
            "required invariant=[Q,3]/[M,3]"
        )
    if anchor_weights.shape != (anchors.shape[0],):
        raise TensorLayoutError(
            f"field=anchor_weights; observed shape={tuple(anchor_weights.shape)}; "
            f"required invariant={(anchors.shape[0],)}"
        )
    query_chunk = 2048
    anchor_chunk = 1024
    result = torch.zeros(query.shape[0], dtype=torch.float32, device=query.device)
    for query_start in range(0, query.shape[0], query_chunk):
        query_end = min(query.shape[0], query_start + query_chunk)
        accumulator = torch.zeros(
            query_end - query_start, dtype=torch.float32, device=query.device
        )
        current_query = query[query_start:query_end]
        for anchor_start in range(0, anchors.shape[0], anchor_chunk):
            anchor_end = min(anchors.shape[0], anchor_start + anchor_chunk)
            current_anchors = anchors[anchor_start:anchor_end]
            difference = current_query[:, None, :] - current_anchors[None, :, :]
            squared = torch.einsum(
                "qmi,ij,qmj->qm", difference, metric, difference
            )
            distance = torch.sqrt(torch.clamp_min(squared, 0.0))
            accumulator.add_(
                compact_kernel(distance, support)
                @ anchor_weights[anchor_start:anchor_end].float()
            )
        result[query_start:query_end] = accumulator
    return result.contiguous()


def build_contact_quadrature(
    centers: torch.Tensor,
    directions: torch.Tensor,
    depth: torch.Tensor,
    confidence: torch.Tensor,
    anchor_positions: torch.Tensor,
    anchor_weights: torch.Tensor,
    metric: torch.Tensor,
    *,
    order: int,
    sigma_min: float,
    sigma_max: float,
    confidence_lambda: float,
    reliable_threshold: float,
    support: float,
    depth_interval: tuple[float, float],
    epsilon: float,
) -> ContactGeometry:
    """Build fixed-width SoA contact geometry for flattened rays.

    All geometry is FP32 on one explicit device. Reliable rays center nodes at
    measured depth; unreliable rays use deterministic prior moments over the
    explicit finite depth interval.
    """
    ray_count = centers.shape[0]
    if centers.shape != (ray_count, 3) or directions.shape != (ray_count, 3):
        raise TensorLayoutError(
            f"field=ray geometry; observed={tuple(centers.shape)}/{tuple(directions.shape)}; "
            "required invariant=[R,3]"
        )
    if depth.shape != (ray_count,) or confidence.shape != (ray_count,):
        raise TensorLayoutError(
            f"field=depth/confidence; observed={tuple(depth.shape)}/{tuple(confidence.shape)}; "
            f"required invariant={(ray_count,)}"
        )
    if not all(torch.isfinite(tensor).all() for tensor in (centers, directions, confidence)):
        raise CoordinateChartError(
            "field=contact inputs; observed nonfinite; required invariant=finite geometry/confidence"
        )
    lower, upper = depth_interval
    if not 0.0 <= lower < upper:
        raise ValueError("depth_interval must satisfy 0 <= lower < upper")
    nodes, base_weights = gauss_legendre(order, centers.device)
    sigma = sigma_min + (sigma_max - sigma_min) / (
        1.0 + confidence_lambda * confidence
    )
    reliable = (
        (confidence >= reliable_threshold)
        & torch.isfinite(depth)
        & (depth >= lower)
        & (depth <= upper)
    )
    integration_depth = 0.5 * (upper - lower) * nodes + 0.5 * (upper + lower)
    prior_query = (
        centers[:, None, :] + integration_depth[None, :, None] * directions[:, None, :]
    ).reshape(-1, 3)
    density = prior_density(
        prior_query, anchor_positions, anchor_weights, metric, support
    ).reshape(ray_count, order)
    integration_weights = 0.5 * (upper - lower) * base_weights
    mass = (density * integration_weights).sum(dim=1)
    mean = (
        density * integration_weights * integration_depth[None, :]
    ).sum(dim=1) / (epsilon + mass)
    variance = (
        density
        * integration_weights
        * (integration_depth[None, :] - mean[:, None]).square()
    ).sum(dim=1) / (epsilon + mass)
    prior_sigma = torch.sqrt(torch.clamp_min(variance, sigma_min * sigma_min))
    center_depth = torch.where(reliable, depth, mean)
    center_sigma = torch.where(reliable, sigma, prior_sigma)
    contact_depth = center_depth[:, None] + center_sigma[:, None] * nodes[None, :]
    contact_depth = contact_depth.clamp(lower, upper).contiguous()
    weights = base_weights[None, :].expand(ray_count, order).clone()
    weights = (weights / weights.sum(dim=1, keepdim=True)).contiguous()
    positions = (
        centers[:, None, :] + contact_depth[:, :, None] * directions[:, None, :]
    ).contiguous()
    flattened = positions.reshape(-1, 3).contiguous()
    return ContactGeometry(
        contact_depth,
        flattened[:, 0].contiguous(),
        flattened[:, 1].contiguous(),
        flattened[:, 2].contiguous(),
        weights.reshape(-1).contiguous(),
    )
