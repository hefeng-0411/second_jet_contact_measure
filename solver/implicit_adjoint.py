"""Matrix-free implicit adjoint and parameter VJP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ..profiling.nvtx import profile_range
from ..energy.total import EnergyContext, TotalEnergy
from ..metriplectic.operator import MetriplecticOperator
from .gmres import GMRESResult, gmres
from .jacobian_actions import (
    apply_F_minus_adjoint,
    apply_F_plus_adjoint,
)
from .newton import NewtonOptions
from .structured_state import StructuredState, inner, scale


@dataclass(frozen=True)
class ImplicitAdjointResult:
    linear_solution: StructuredState
    state_minus_adjoint: StructuredState
    converged: bool
    iterations: int
    residual_norm: float


@profile_range("P3 implicit adjoint")
def implicit_adjoint(
    state_plus: StructuredState,
    state_minus: StructuredState,
    incoming: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    options: NewtonOptions | None = None,
) -> ImplicitAdjointResult:
    """Solve ``F_+* z=lambda_+`` and return ``-F_-* z``."""
    options = options or NewtonOptions()

    def adjoint_action(vector: StructuredState) -> StructuredState:
        with torch.enable_grad():
            return apply_F_plus_adjoint(
                state_plus,
                state_minus,
                vector,
                time_step,
                energy,
                operator,
                context,
                gonzalez_epsilon=options.gonzalez_epsilon,
            )

    solve: GMRESResult = gmres(
        adjoint_action,
        incoming,
        tolerance=options.gmres_tolerance,
        restart=options.gmres_restart,
        max_iterations=options.gmres_max_iterations,
    )
    with torch.enable_grad():
        state_minus_adjoint = scale(
            apply_F_minus_adjoint(
                state_plus,
                state_minus,
                solve.solution,
                time_step,
                energy,
                operator,
                context,
                gonzalez_epsilon=options.gonzalez_epsilon,
            ),
            -1.0,
        ).masked()
    return ImplicitAdjointResult(
        solve.solution,
        state_minus_adjoint,
        solve.converged,
        solve.iterations,
        solve.residual_norm,
    )


def implicit_parameter_vjp(
    parameters: tuple[torch.Tensor, ...],
    residual_builder: Callable[..., StructuredState],
    adjoint_solution: StructuredState,
) -> tuple[torch.Tensor | None, ...]:
    """Return ``-F_theta* z`` for a functional residual parameterization."""
    residual = residual_builder(*parameters)
    scalar = inner(residual, adjoint_solution)
    gradients = torch.autograd.grad(
        scalar,
        parameters,
        allow_unused=True,
        create_graph=False,
    )
    return tuple(None if gradient is None else -gradient for gradient in gradients)
