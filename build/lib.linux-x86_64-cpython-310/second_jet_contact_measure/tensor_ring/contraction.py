"""Contraction-only tensor-ring evaluation with FP32 accumulation."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..basis.bspline import BSplineSupport
from ..errors import TensorLayoutError
from .layout import TensorRingLayout
from .state import TensorRingState


@dataclass(frozen=True)
class RingBasisInputs:
    """Sparse spatial and dense factor bases for independent query rows."""

    batch_indices: torch.Tensor
    spatial: BSplineSupport
    normal: torch.Tensor
    curvature: torch.Tensor
    appearance: torch.Tensor


@dataclass(frozen=True)
class RingContraction:
    """Ordered contraction intermediates, log density, and positive density."""

    appearance_tail: torch.Tensor
    curvature_tail: torch.Tensor
    normal_tail: torch.Tensor
    spatial_head: torch.Tensor
    log_density: torch.Tensor
    density: torch.Tensor


def _validate_inputs(layout: TensorRingLayout, inputs: RingBasisInputs) -> int:
    count = inputs.batch_indices.shape[0]
    if inputs.batch_indices.ndim != 1 or inputs.batch_indices.dtype not in {
        torch.int32,
        torch.int64,
    }:
        raise TensorLayoutError("ring batch indices must be integer [Q]")
    if inputs.spatial.indices.shape[0] != count:
        raise TensorLayoutError("spatial support row count must match queries")
    expected = (
        (inputs.normal, layout.normal_dimension, "normal"),
        (inputs.curvature, layout.curvature_dimension, "curvature"),
        (inputs.appearance, layout.appearance_dimension, "appearance"),
    )
    for tensor, dimension, name in expected:
        if tensor.shape != (count, dimension):
            raise TensorLayoutError(
                f"tensor={name} basis; observed={tuple(tensor.shape)}; "
                f"required={(count, dimension)}"
            )
    if count and (
        int(inputs.batch_indices.min().item()) < 0
        or int(inputs.batch_indices.max().item()) >= layout.batch_size
    ):
        raise TensorLayoutError("ring batch indices outside layout batch")
    if inputs.spatial.indices.numel() and (
        int(inputs.spatial.indices.min().item()) < 0
        or int(inputs.spatial.indices.max().item()) >= layout.spatial_dimension
    ):
        raise TensorLayoutError("ring spatial indices outside lattice")
    return count


def _contract_raw_cores(
    layout: TensorRingLayout,
    gx: torch.Tensor,
    gn: torch.Tensor,
    gb: torch.Tensor,
    ga: torch.Tensor,
    inputs: RingBasisInputs,
) -> RingContraction:
    _validate_inputs(layout, inputs)
    batch = inputs.batch_indices.to(torch.int64)
    r1, r2, r3 = layout.ranks
    gx_flat = gx.reshape(layout.batch_size, layout.spatial_dimension, -1)[..., :r1].float()
    gn_logical = gn[:, :, :r1, :r2].float()
    gb_logical = gb[:, :, :r2, :r3].float()
    ga_logical = ga[:, :, :r3].float()
    ga_query = ga_logical.index_select(0, batch)
    appearance_tail = torch.einsum(
        "qag,qa->qg", ga_query, inputs.appearance.float()
    )
    gb_query = gb_logical.index_select(0, batch)
    curvature_tail = torch.einsum(
        "qkbg,qk,qg->qb",
        gb_query,
        inputs.curvature.float(),
        appearance_tail,
    )
    gn_query = gn_logical.index_select(0, batch)
    normal_tail = torch.einsum(
        "qjab,qj,qb->qa",
        gn_query,
        inputs.normal.float(),
        curvature_tail,
    )
    spatial_query = gx_flat[
        batch[:, None], inputs.spatial.indices.to(torch.int64)
    ]
    spatial_head = torch.einsum(
        "qsa,qs->qa", spatial_query, inputs.spatial.values.float()
    )
    log_density = torch.einsum(
        "qa,qa->q", spatial_head, normal_tail
    ).contiguous()
    return RingContraction(
        appearance_tail.contiguous(),
        curvature_tail.contiguous(),
        normal_tail.contiguous(),
        spatial_head.contiguous(),
        log_density,
        torch.empty_like(log_density),
    )


def contract_log_density(
    state: TensorRingState,
    inputs: RingBasisInputs,
    *,
    use_master: bool = True,
) -> RingContraction:
    """Evaluate the prescribed ``Ga→GB→Gn→Gx`` order without ``C``."""
    state.validate()
    cores = state.master_cores if use_master else state.storage_cores
    return _contract_raw_cores(state.layout, *cores, inputs)


def contract_density(
    state: TensorRingState,
    inputs: RingBasisInputs,
    *,
    log_min: float = -20.0,
    log_max: float = 20.0,
    use_master: bool = True,
) -> RingContraction:
    """Exponentiate clipped log density in FP32."""
    if log_min >= log_max:
        raise ValueError("log density bounds must be strictly ordered")
    result = contract_log_density(state, inputs, use_master=use_master)
    density = torch.exp(result.log_density.float().clamp(log_min, log_max))
    return RingContraction(
        result.appearance_tail,
        result.curvature_tail,
        result.normal_tail,
        result.spatial_head,
        result.log_density,
        density.contiguous(),
    )
