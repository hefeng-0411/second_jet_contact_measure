"""Contraction-based tensor-ring core JVPs and VJPs."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..contact.moments import stable_segmented_reduce
from ..errors import TensorLayoutError
from .contraction import (
    RingBasisInputs,
    _contract_raw_cores,
    contract_log_density,
)
from .state import TensorRingState


@dataclass(frozen=True)
class RingCoreTangents:
    """Physical-layout tangent or cotangent tensors for all four cores."""

    gx: torch.Tensor
    gn: torch.Tensor
    gb: torch.Tensor
    ga: torch.Tensor


def _validate_tangents(state: TensorRingState, tangents: RingCoreTangents) -> None:
    for name, value, shape in (
        ("Gx", tangents.gx, state.layout.gx_shape),
        ("Gn", tangents.gn, state.layout.gn_shape),
        ("GB", tangents.gb, state.layout.gb_shape),
        ("Ga", tangents.ga, state.layout.ga_shape),
    ):
        if value.shape != shape:
            raise TensorLayoutError(
                f"tensor={name} tangent; observed={tuple(value.shape)}; required={shape}"
            )


def ring_jvp(
    state: TensorRingState,
    inputs: RingBasisInputs,
    tangents: RingCoreTangents,
) -> torch.Tensor:
    """Sum the four multilinear directional contractions exactly."""
    state.validate()
    _validate_tangents(state, tangents)
    gx, gn, gb, ga = state.master_cores
    terms = (
        _contract_raw_cores(
            state.layout, tangents.gx, gn, gb, ga, inputs
        ).log_density,
        _contract_raw_cores(
            state.layout, gx, tangents.gn, gb, ga, inputs
        ).log_density,
        _contract_raw_cores(
            state.layout, gx, gn, tangents.gb, ga, inputs
        ).log_density,
        _contract_raw_cores(
            state.layout, gx, gn, gb, tangents.ga, inputs
        ).log_density,
    )
    return sum(terms).contiguous()


def ring_vjp(
    state: TensorRingState,
    inputs: RingBasisInputs,
    cotangent: torch.Tensor,
) -> RingCoreTangents:
    """Return exact core cotangents without materializing a dense Jacobian."""
    state.validate()
    result = contract_log_density(state, inputs)
    count = result.log_density.shape[0]
    if cotangent.shape != (count,):
        raise TensorLayoutError(
            f"tensor=cotangent; observed={tuple(cotangent.shape)}; required={(count,)}"
        )
    layout = state.layout
    batch = inputs.batch_indices.to(torch.int64)
    r1, r2, r3 = layout.ranks
    gx, gn, gb, ga = state.master_cores
    gn_query = gn[:, :, :r1, :r2].index_select(0, batch)
    gb_query = gb[:, :, :r2, :r3].index_select(0, batch)
    prefix_beta = torch.einsum(
        "qa,qjab,qj->qb",
        result.spatial_head,
        gn_query,
        inputs.normal.float(),
    )
    prefix_gamma = torch.einsum(
        "qb,qkbg,qk->qg",
        prefix_beta,
        gb_query,
        inputs.curvature.float(),
    )
    gx_gradient = torch.zeros_like(gx)
    gn_gradient = torch.zeros_like(gn)
    gb_gradient = torch.zeros_like(gb)
    ga_gradient = torch.zeros_like(ga)
    support_count = inputs.spatial.indices.shape[1]
    segments = (
        batch[:, None] * layout.spatial_dimension
        + inputs.spatial.indices.to(torch.int64)
    ).reshape(-1)
    gx_values = (
        result.normal_tail[:, None, :]
        .expand(-1, support_count, -1)
        .reshape(-1, r1)
    )
    gx_weights = (
        cotangent.float()[:, None] * inputs.spatial.values.float()
    ).reshape(-1)
    gx_reduced = stable_segmented_reduce(
        segments,
        gx_values,
        gx_weights,
        layout.batch_size * layout.spatial_dimension,
    ).numerator.reshape(layout.batch_size, layout.spatial_dimension, r1)
    nx, ny, nz = layout.lattice_shape
    gx_gradient[..., :r1] = gx_reduced.reshape(
        layout.batch_size, nz, ny, nx, r1
    )
    for batch_index in range(layout.batch_size):
        selected = torch.nonzero(batch == batch_index, as_tuple=False).flatten()
        if selected.numel() == 0:
            continue
        c = cotangent.index_select(0, selected).float()
        normal_basis = inputs.normal.index_select(0, selected).float()
        curvature_basis = inputs.curvature.index_select(0, selected).float()
        appearance_basis = inputs.appearance.index_select(0, selected).float()
        spatial_head = result.spatial_head.index_select(0, selected)
        curvature_tail = result.curvature_tail.index_select(0, selected)
        appearance_tail = result.appearance_tail.index_select(0, selected)
        current_prefix_beta = prefix_beta.index_select(0, selected)
        current_prefix_gamma = prefix_gamma.index_select(0, selected)
        gn_gradient[batch_index, :, :r1, :r2] = torch.einsum(
            "q,qj,qa,qb->jab",
            c,
            normal_basis,
            spatial_head,
            curvature_tail,
        )
        gb_gradient[batch_index, :, :r2, :r3] = torch.einsum(
            "q,qk,qb,qg->kbg",
            c,
            curvature_basis,
            current_prefix_beta,
            appearance_tail,
        )
        ga_gradient[batch_index, :, :r3] = torch.einsum(
            "q,qa,qg->ag",
            c,
            appearance_basis,
            current_prefix_gamma,
        )
    masks = layout.padded_masks(gx.device)
    return RingCoreTangents(
        (gx_gradient * masks["Gx"]).contiguous(),
        (gn_gradient * masks["Gn"]).contiguous(),
        (gb_gradient * masks["GB"]).contiguous(),
        (ga_gradient * masks["Ga"]).contiguous(),
    )
