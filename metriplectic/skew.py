"""Matrix-free local unconstrained and skew-adjoint actions."""

from __future__ import annotations

import torch

from ..solver.structured_state import StructuredState, from_cores, scale, subtract


def forward_local_shift(value: torch.Tensor, axis: int) -> torch.Tensor:
    zero_shape = list(value.shape)
    zero_shape[axis] = 1
    zero = torch.zeros(zero_shape, dtype=value.dtype, device=value.device)
    return torch.cat((zero, value.narrow(axis, 0, value.shape[axis] - 1)), dim=axis)


def adjoint_local_shift(value: torch.Tensor, axis: int) -> torch.Tensor:
    zero_shape = list(value.shape)
    zero_shape[axis] = 1
    zero = torch.zeros(zero_shape, dtype=value.dtype, device=value.device)
    return torch.cat((value.narrow(axis, 1, value.shape[axis] - 1), zero), dim=axis)


def _axes() -> tuple[int, int, int, int]:
    # Gx uses x-adjacency; factor cores use their ordered basis adjacency.
    return (3, 1, 1, 1)


def apply_q(
    state: StructuredState, vector: StructuredState, scale_value: float
) -> StructuredState:
    cores = []
    for state_core, vector_core, axis in zip(state.cores, vector.cores, _axes()):
        coefficient = 1.0 + 0.1 * torch.tanh(state_core)
        cores.append(scale_value * coefficient * forward_local_shift(vector_core, axis))
    return from_cores(state.layout, tuple(cores)).masked()


def apply_q_adjoint(
    state: StructuredState, vector: StructuredState, scale_value: float
) -> StructuredState:
    cores = []
    for state_core, vector_core, axis in zip(state.cores, vector.cores, _axes()):
        coefficient = 1.0 + 0.1 * torch.tanh(state_core)
        cores.append(
            scale_value * adjoint_local_shift(coefficient * vector_core, axis)
        )
    return from_cores(state.layout, tuple(cores)).masked()


def apply_j(
    state: StructuredState, vector: StructuredState, scale_value: float
) -> StructuredState:
    return scale(
        subtract(
            apply_q(state, vector, scale_value),
            apply_q_adjoint(state, vector, scale_value),
        ),
        0.5,
    ).masked()


def apply_j_adjoint(
    state: StructuredState, vector: StructuredState, scale_value: float
) -> StructuredState:
    return scale(apply_j(state, vector, scale_value), -1.0)
