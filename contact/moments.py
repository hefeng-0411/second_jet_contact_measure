"""Stable sorted reductions for spatial and factor-basis moments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from ..profiling.nvtx import profile_range
from ..anchors.feature_anchors import AnchorSet
from ..basis.bspline import cubic_bspline_support
from ..basis.bspline import BSplineSupport
from ..errors import TensorLayoutError


@dataclass(frozen=True)
class SegmentedMoments:
    """Numerator, scalar mass, and normalized feature moment."""

    numerator: torch.Tensor
    mass: torch.Tensor
    normalized: torch.Tensor


@dataclass(frozen=True)
class BasisMoments:
    """Separate factor-basis feature moments and absolute masses."""

    values: torch.Tensor
    mass: torch.Tensor


@profile_range("P2 moment reduction")
def stable_segmented_reduce(
    segment_ids: torch.Tensor,
    values: torch.Tensor,
    weights: torch.Tensor,
    segment_count: int,
    *,
    epsilon: float = 1.0e-8,
) -> SegmentedMoments:
    """Sort by segment and reduce each contiguous run in deterministic order."""
    if segment_ids.ndim != 1 or segment_ids.dtype not in {
        torch.int32,
        torch.int64,
    }:
        raise TensorLayoutError("segment_ids must be INT32/INT64 [Q]")
    if values.ndim != 2 or values.shape[0] != segment_ids.shape[0]:
        raise TensorLayoutError("segmented values must be [Q,D]")
    if weights.shape != (segment_ids.shape[0],):
        raise TensorLayoutError("segmented weights must be [Q]")
    if segment_count <= 0 or epsilon <= 0:
        raise ValueError("segment_count and epsilon must be positive")
    if segment_ids.numel() and (
        int(segment_ids.min().item()) < 0
        or int(segment_ids.max().item()) >= segment_count
    ):
        raise TensorLayoutError("segment_ids lie outside segment_count")
    order = torch.argsort(segment_ids.to(torch.int64), stable=True)
    sorted_segments = segment_ids.index_select(0, order).to(torch.int64)
    sorted_values = values.index_select(0, order).float()
    sorted_weights = weights.index_select(0, order).float()
    numerator = torch.zeros(
        (segment_count, values.shape[1]),
        dtype=torch.float32,
        device=values.device,
    )
    mass = torch.zeros(
        segment_count, dtype=torch.float32, device=values.device
    )
    if sorted_segments.numel():
        boundaries = torch.nonzero(
            torch.cat(
                (
                    torch.ones(1, dtype=torch.bool, device=values.device),
                    sorted_segments[1:] != sorted_segments[:-1],
                    torch.ones(1, dtype=torch.bool, device=values.device),
                )
            ),
            as_tuple=False,
        ).flatten()
        for boundary_index in range(boundaries.numel() - 1):
            start = int(boundaries[boundary_index].item())
            end = int(boundaries[boundary_index + 1].item())
            segment = int(sorted_segments[start].item())
            current_weights = sorted_weights[start:end]
            mass[segment] = current_weights.sum()
            numerator[segment] = (
                sorted_values[start:end] * current_weights[:, None]
            ).sum(dim=0)
    normalized = numerator / (epsilon + mass[:, None])
    return SegmentedMoments(
        numerator.contiguous(), mass.contiguous(), normalized.contiguous()
    )


def spatial_contact_moments(
    batch_indices: torch.Tensor,
    support: BSplineSupport,
    features: torch.Tensor,
    reliability: torch.Tensor,
    batch_size: int,
    *,
    epsilon: float = 1.0e-8,
) -> SegmentedMoments:
    """Reduce compact contact supports into ``[B,Nx,D]`` spatial moments."""
    count, support_count = support.indices.shape
    if batch_indices.shape != (count,) or reliability.shape != (count,):
        raise TensorLayoutError("spatial contact batch/reliability must be [Q]")
    if features.ndim != 2 or features.shape[0] != count:
        raise TensorLayoutError("spatial contact features must be [Q,D]")
    lattice_count = (
        support.lattice_shape[0]
        * support.lattice_shape[1]
        * support.lattice_shape[2]
    )
    segments = (
        batch_indices.to(torch.int64)[:, None] * lattice_count
        + support.indices.to(torch.int64)
    ).reshape(-1)
    weights = (
        reliability.float()[:, None] * support.values.float()
    ).reshape(-1)
    expanded_features = (
        features[:, None, :]
        .expand(-1, support_count, -1)
        .reshape(-1, features.shape[1])
    )
    reduced = stable_segmented_reduce(
        segments,
        expanded_features,
        weights,
        batch_size * lattice_count,
        epsilon=epsilon,
    )
    return SegmentedMoments(
        reduced.numerator.reshape(batch_size, lattice_count, -1).contiguous(),
        reduced.mass.reshape(batch_size, lattice_count).contiguous(),
        reduced.normalized.reshape(batch_size, lattice_count, -1).contiguous(),
    )


def spatial_anchor_moments(
    batch_indices: torch.Tensor,
    anchors: AnchorSet,
    lattice_shape: tuple[int, int, int],
    batch_size: int,
    *,
    metric_inverse: torch.Tensor | None = None,
    output_dimension: int | None = None,
    epsilon: float = 1.0e-8,
) -> SegmentedMoments:
    """Scatter one compact feature/structure/voxel anchor set to the lattice.

    Anchor weights enter exactly once. Invalid anchors are retained as zero
    slots so incomplete Protocol 1 inputs cannot contribute hidden mass.
    """
    count = anchors.positions.shape[0]
    if batch_indices.shape != (count,):
        raise TensorLayoutError("anchor batch indices must be [M]")
    if output_dimension is None:
        output_dimension = anchors.features.shape[1]
    if output_dimension < anchors.features.shape[1]:
        raise TensorLayoutError(
            "anchor output_dimension cannot truncate projected features"
        )
    padded_features = torch.zeros(
        (count, output_dimension),
        dtype=torch.float32,
        device=anchors.features.device,
    )
    padded_features[:, : anchors.features.shape[1]] = anchors.features.float()
    validity = anchors.validity_mask.to(
        device=anchors.weights.device, dtype=torch.float32
    )
    support = cubic_bspline_support(
        anchors.positions,
        lattice_shape,
        metric_inverse=metric_inverse,
        storage_dtype=torch.float32,
    )
    return spatial_contact_moments(
        batch_indices,
        support,
        padded_features,
        anchors.weights.float() * validity,
        batch_size,
        epsilon=epsilon,
    )


def combine_spatial_moments(
    sources: Sequence[SegmentedMoments],
    coefficients: Sequence[float],
    *,
    epsilon: float = 1.0e-8,
) -> SegmentedMoments:
    """Combine ray/feature/structure/voxel moments by explicit weighted sums."""
    if not sources or len(sources) != len(coefficients):
        raise ValueError("moment sources and coefficients must be nonempty and equal")
    reference_shape = sources[0].numerator.shape
    reference_mass = sources[0].mass.shape
    if any(
        source.numerator.shape != reference_shape
        or source.mass.shape != reference_mass
        for source in sources
    ):
        raise TensorLayoutError("all spatial moment sources must share shapes")
    numerator = sum(
        coefficient * source.numerator
        for source, coefficient in zip(sources, coefficients)
    )
    mass = sum(
        coefficient * source.mass
        for source, coefficient in zip(sources, coefficients)
    )
    normalized = numerator / (epsilon + mass[..., None])
    return SegmentedMoments(
        numerator.contiguous(), mass.contiguous(), normalized.contiguous()
    )


def basis_moments(
    batch_indices: torch.Tensor,
    basis: torch.Tensor,
    features: torch.Tensor,
    weights: torch.Tensor,
    batch_size: int,
    *,
    epsilon: float = 1.0e-8,
) -> BasisMoments:
    """Reduce normal, curvature, or appearance moments separately by batch."""
    count = basis.shape[0]
    if basis.ndim != 2 or features.ndim != 2 or features.shape[0] != count:
        raise TensorLayoutError("basis/features must be [Q,N]/[Q,D]")
    if batch_indices.shape != (count,) or weights.shape != (count,):
        raise TensorLayoutError("basis batch indices and weights must be [Q]")
    values = torch.zeros(
        (batch_size, basis.shape[1], features.shape[1]),
        dtype=torch.float32,
        device=features.device,
    )
    mass = torch.zeros(
        (batch_size, basis.shape[1]),
        dtype=torch.float32,
        device=features.device,
    )
    for batch in range(batch_size):
        selected = torch.nonzero(
            batch_indices == batch, as_tuple=False
        ).flatten()
        if selected.numel() == 0:
            continue
        current_basis = basis.index_select(0, selected).float()
        current_weights = weights.index_select(0, selected).float()
        current_features = features.index_select(0, selected).float()
        weighted_basis = current_basis * current_weights[:, None]
        numerator = torch.einsum(
            "qn,qd->nd", weighted_basis, current_features
        )
        current_mass = (
            current_basis.abs() * current_weights[:, None]
        ).sum(dim=0)
        values[batch] = numerator / (epsilon + current_mass[:, None])
        mass[batch] = current_mass
    return BasisMoments(values.contiguous(), mass.contiguous())
