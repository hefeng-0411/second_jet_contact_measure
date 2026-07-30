"""Public implicit step and preallocated steady-state buffer interface."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..energy.total import EnergyContext, TotalEnergy
from ..metriplectic.operator import MetriplecticOperator
from .newton import NewtonOptions, NewtonResult, implicit_newton_step
from .structured_state import StructuredState


@dataclass(frozen=True)
class SolverBuffers:
    """Protocol 2-layout buffers reserved outside inner Krylov iterations."""

    residual: StructuredState
    krylov_work: StructuredState
    adjoint_work: StructuredState


def allocate_solver_buffers(state: StructuredState) -> SolverBuffers:
    return SolverBuffers(
        StructuredState.zeros(state.layout, device=state.device),
        StructuredState.zeros(state.layout, device=state.device),
        StructuredState.zeros(state.layout, device=state.device),
    )


def implicit_step(
    state_minus: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    options: NewtonOptions | None = None,
    buffers: SolverBuffers | None = None,
) -> NewtonResult:
    if buffers is not None and buffers.residual.layout != state_minus.layout:
        raise ValueError("solver buffers must match the structured state layout")
    return implicit_newton_step(
        state_minus, time_step, energy, operator, context, options
    )
