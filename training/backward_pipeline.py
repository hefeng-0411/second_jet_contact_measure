"""Protocol 3 implicit-adjoint backward composition."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..profiling.nvtx import profile_range
from ..energy.total import EnergyContext, TotalEnergy, first_variation
from ..metriplectic.operator import MetriplecticOperator
from ..solver.implicit_adjoint import implicit_adjoint
from ..solver.newton import NewtonOptions
from ..solver.structured_state import StructuredState, inner
from .forward_pipeline import ForwardResult
from .solver_consensus import require_global_solver_success


@dataclass(frozen=True)
class BackwardResult:
    initial_state_adjoint: StructuredState
    parameter_gradients: tuple[torch.Tensor | None]
    adjoint_residuals: tuple[float]


@profile_range("P5 backward")
def implicit_backward(
    forward: ForwardResult,
    *,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    energy_context: EnergyContext,
    time_steps: list[float] | tuple[float],
    initialization_parameters: list[torch.Tensor] | tuple[torch.Tensor],
    options: NewtonOptions,
) -> BackwardResult:
    if len(time_steps) != len(forward.solves):
        raise ValueError("backward time steps differ from forward solve count")
    incoming = first_variation(energy, forward.terminal_state, energy_context)
    residuals: list[float] = []
    for index in reversed(range(len(time_steps))):
        result = None
        solve_error: BaseException | None = None
        try:
            result = implicit_adjoint(
                forward.states[index + 1],
                forward.states[index],
                incoming,
                time_steps[index],
                energy,
                operator,
                energy_context,
                options,
            )
        except (torch.OutOfMemoryError, RuntimeError, FloatingPointError) as error:
            solve_error = error
        result = require_global_solver_success(
            result,
            solve_error,
            phase="adjoint",
            device=incoming.device,
        )
        incoming = result.state_minus_adjoint
        residuals.append(result.residual_norm)
    parameters = tuple(initialization_parameters)
    if parameters:
        scalar = inner(forward.initial_state, incoming)
        if scalar.requires_grad:
            gradients = torch.autograd.grad(
                scalar,
                parameters,
                allow_unused=True,
                retain_graph=False,
            )
        else:
            gradients = tuple(None for _ in parameters)
    else:
        gradients = tuple()
    return BackwardResult(incoming, gradients, tuple(reversed(residuals)))
