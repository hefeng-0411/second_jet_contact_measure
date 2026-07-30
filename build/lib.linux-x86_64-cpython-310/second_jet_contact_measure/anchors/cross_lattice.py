"""Compact metric kernels without dense cross-lattice all-pairs storage."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..errors import TensorLayoutError
from .feature_anchors import AnchorSet


@dataclass(frozen=True)
class CrossLatticeCoupling:
    """Sparse COO compact coupling in stable left-major order."""

    left_indices: torch.Tensor
    right_indices: torch.Tensor
    weights: torch.Tensor
    left_count: int
    right_count: int


def _metric_squared(delta: torch.Tensor, metric: torch.Tensor) -> torch.Tensor:
    if metric.shape != (3, 3):
        raise TensorLayoutError("compact kernel metric must be [3,3]")
    return torch.einsum(
        "...i,ij,...j->...",
        delta,
        metric.to(device=delta.device, dtype=delta.dtype),
        delta,
    )


def wendland_c2(delta: torch.Tensor, metric: torch.Tensor, support: float) -> torch.Tensor:
    """Evaluate the compact nonnegative ``(1-r)^4(4r+1)`` metric kernel."""
    if delta.shape[-1] != 3 or not delta.dtype.is_floating_point:
        raise TensorLayoutError("kernel displacement must be floating [...,3]")
    if support <= 0:
        raise ValueError("kernel support must be positive")
    source = delta if delta.dtype in {torch.float32, torch.float64} else delta.float()
    distance = torch.sqrt(torch.clamp_min(_metric_squared(source, metric), 0.0))
    ratio = distance / support
    remaining = torch.clamp(1.0 - ratio, min=0.0)
    return (remaining.pow(4) * (4.0 * ratio + 1.0)).contiguous()


def wendland_c2_gradient(
    delta: torch.Tensor,
    metric: torch.Tensor,
    support: float,
    epsilon: float = 1.0e-12,
) -> torch.Tensor:
    """Return the exact gradient of the compact kernel with respect to ``delta``."""
    if support <= 0 or epsilon <= 0:
        raise ValueError("support and epsilon must be positive")
    source = delta if delta.dtype in {torch.float32, torch.float64} else delta.float()
    metric_source = metric.to(device=source.device, dtype=source.dtype)
    g_delta = torch.einsum("ij,...j->...i", metric_source, source)
    distance = torch.sqrt(
        torch.clamp_min(torch.einsum("...i,...i->...", source, g_delta), 0.0)
        + epsilon
    )
    ratio = distance / support
    active = ratio < 1.0
    derivative_distance = (
        -20.0 * ratio * torch.clamp(1.0 - ratio, min=0.0).pow(3) / support
    )
    gradient = derivative_distance[..., None] * g_delta / distance[..., None]
    return torch.where(active[..., None], gradient, torch.zeros_like(gradient)).contiguous()


def compact_cross_lattice(
    left_positions: torch.Tensor,
    right_positions: torch.Tensor,
    metric: torch.Tensor,
    support: float,
    *,
    left_chunk: int = 512,
    right_chunk: int = 1024,
) -> CrossLatticeCoupling:
    """Build stable compact COO coupling without retaining a dense pair matrix."""
    if (
        left_positions.ndim != 2
        or right_positions.ndim != 2
        or left_positions.shape[1] != 3
        or right_positions.shape[1] != 3
    ):
        raise TensorLayoutError("cross-lattice positions must be [M,3] and [N,3]")
    if left_chunk <= 0 or right_chunk <= 0:
        raise ValueError("cross-lattice chunks must be positive")
    left_rows: list[torch.Tensor] = []
    right_rows: list[torch.Tensor] = []
    weight_rows: list[torch.Tensor] = []
    for left_start in range(0, left_positions.shape[0], left_chunk):
        left_end = min(left_positions.shape[0], left_start + left_chunk)
        current_left = left_positions[left_start:left_end].float()
        for right_start in range(0, right_positions.shape[0], right_chunk):
            right_end = min(right_positions.shape[0], right_start + right_chunk)
            delta = (
                current_left[:, None, :]
                - right_positions[right_start:right_end].float()[None, :, :]
            )
            weights = wendland_c2(delta, metric, support)
            local = torch.nonzero(weights > 0, as_tuple=False)
            if local.numel() == 0:
                continue
            left_rows.append((local[:, 0] + left_start).to(torch.int32))
            right_rows.append((local[:, 1] + right_start).to(torch.int32))
            weight_rows.append(weights[local[:, 0], local[:, 1]])
    device = left_positions.device
    return CrossLatticeCoupling(
        torch.cat(left_rows).contiguous()
        if left_rows
        else torch.empty((0,), dtype=torch.int32, device=device),
        torch.cat(right_rows).contiguous()
        if right_rows
        else torch.empty((0,), dtype=torch.int32, device=device),
        torch.cat(weight_rows).float().contiguous()
        if weight_rows
        else torch.empty((0,), dtype=torch.float32, device=device),
        left_positions.shape[0],
        right_positions.shape[0],
    )


def compact_anchor_interpolation(
    query: torch.Tensor,
    anchors: AnchorSet,
    metric: torch.Tensor,
    support: float,
    *,
    query_chunk: int = 1024,
    anchor_chunk: int = 1024,
    epsilon: float = 1.0e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return compact weighted feature interpolation and scalar anchor density."""
    if query.ndim != 2 or query.shape[1] != 3:
        raise TensorLayoutError("anchor interpolation query must be [Q,3]")
    if query_chunk <= 0 or anchor_chunk <= 0 or epsilon <= 0:
        raise ValueError("chunks and epsilon must be positive")
    feature_dimension = anchors.features.shape[1]
    features = torch.zeros(
        (query.shape[0], feature_dimension),
        dtype=torch.float32,
        device=query.device,
    )
    density = torch.zeros(
        query.shape[0], dtype=torch.float32, device=query.device
    )
    valid_anchor_indices = torch.nonzero(
        anchors.validity_mask, as_tuple=False
    ).flatten()
    positions = anchors.positions.index_select(0, valid_anchor_indices).to(query.device)
    anchor_features = anchors.features.index_select(
        0, valid_anchor_indices
    ).to(query.device)
    anchor_weights = anchors.weights.index_select(
        0, valid_anchor_indices
    ).to(query.device)
    for query_start in range(0, query.shape[0], query_chunk):
        query_end = min(query.shape[0], query_start + query_chunk)
        numerator = torch.zeros(
            (query_end - query_start, feature_dimension),
            dtype=torch.float32,
            device=query.device,
        )
        mass = torch.zeros(
            query_end - query_start, dtype=torch.float32, device=query.device
        )
        current_query = query[query_start:query_end].float()
        for anchor_start in range(0, positions.shape[0], anchor_chunk):
            anchor_end = min(positions.shape[0], anchor_start + anchor_chunk)
            kernel = wendland_c2(
                current_query[:, None, :]
                - positions[anchor_start:anchor_end][None, :, :],
                metric,
                support,
            )
            weighted = kernel * anchor_weights[anchor_start:anchor_end][None, :]
            mass.add_(weighted.sum(dim=1))
            numerator.add_(
                weighted @ anchor_features[anchor_start:anchor_end].float()
            )
        density[query_start:query_end] = mass
        features[query_start:query_end] = numerator / (epsilon + mass[:, None])
    return features.contiguous(), density.contiguous()
