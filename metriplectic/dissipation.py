"""Positive local lower-triangular factor and dissipative action."""

from __future__ import annotations

import torch
import torch.nn.functional as functional

from .skew import adjoint_local_shift, forward_local_shift
from ..solver.structured_state import StructuredState, add, from_cores, scale


def _axes() -> tuple[int, int, int, int]:
    return (3, 1, 1, 1)


def positive_diagonal(
    state_core: torch.Tensor, diagonal_raw: float, epsilon_l: float
) -> torch.Tensor:
    return epsilon_l + functional.softplus(
        torch.as_tensor(
            diagonal_raw, dtype=state_core.dtype, device=state_core.device
        )
        + 0.1 * torch.tanh(state_core)
    )


def apply_l(
    state: StructuredState,
    vector: StructuredState,
    *,
    diagonal_raw: float,
    lower_scale: float,
    epsilon_l: float,
) -> StructuredState:
    values = []
    for state_core, vector_core, axis in zip(state.cores, vector.cores, _axes()):
        diagonal = positive_diagonal(state_core, diagonal_raw, epsilon_l)
        values.append(
            diagonal * vector_core
            + lower_scale * forward_local_shift(vector_core, axis)
        )
    return from_cores(state.layout, tuple(values)).masked()


def apply_l_adjoint(
    state: StructuredState,
    vector: StructuredState,
    *,
    diagonal_raw: float,
    lower_scale: float,
    epsilon_l: float,
) -> StructuredState:
    values = []
    for state_core, vector_core, axis in zip(state.cores, vector.cores, _axes()):
        diagonal = positive_diagonal(state_core, diagonal_raw, epsilon_l)
        values.append(
            diagonal * vector_core
            + lower_scale * adjoint_local_shift(vector_core, axis)
        )
    return from_cores(state.layout, tuple(values)).masked()


def apply_m(
    state: StructuredState,
    vector: StructuredState,
    *,
    diagonal_raw: float,
    lower_scale: float,
    epsilon_l: float,
    epsilon_m: float,
) -> StructuredState:
    adjoint = apply_l_adjoint(
        state,
        vector,
        diagonal_raw=diagonal_raw,
        lower_scale=lower_scale,
        epsilon_l=epsilon_l,
    )
    factored = apply_l(
        state,
        adjoint,
        diagonal_raw=diagonal_raw,
        lower_scale=lower_scale,
        epsilon_l=epsilon_l,
    )
    return add(factored, scale(vector, epsilon_m)).masked()
