"""Direct P1→P2→P3 forward composition on the Protocol 4 mesh."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from ..energy.total import EnergyContext, TotalEnergy
from ..metriplectic.operator import MetriplecticOperator
from ..solver.implicit_step import implicit_step
from ..solver.newton import NewtonOptions, NewtonResult
from ..solver.residual import evaluate_residual
from ..solver.structured_state import StructuredState, inner
from .solver_consensus import require_global_solver_success


@dataclass(frozen=True)
class ForwardResult:
    observations: object
    initial_state: StructuredState
    states: tuple[StructuredState]
    solves: tuple[NewtonResult]
    path_energies: tuple[torch.Tensor]
    residual_squared_norms: tuple[torch.Tensor]
    chain_defects: tuple[torch.Tensor]
    skew_defects: tuple[torch.Tensor]

    @property
    def terminal_state(self) -> StructuredState:
        return self.states[-1]


def execute_forward_pipeline(
    p1_loader: Callable[[], object],
    p2_initializer: Callable[[object], StructuredState],
    *,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    energy_context: EnergyContext,
    time_steps: list[float] | tuple[float],
    options: NewtonOptions,
) -> ForwardResult:
    if not time_steps or any(value <= 0 for value in time_steps):
        raise ValueError("time steps must be positive and nonempty")
    observations = p1_loader()
    initial = p2_initializer(observations)
    initial.validate()
    states = [initial]
    solves: list[NewtonResult] = []
    energies = [energy(initial, energy_context)]
    residual_norms: list[torch.Tensor] = []
    chains: list[torch.Tensor] = []
    skews: list[torch.Tensor] = []
    current = initial
    for time_step in time_steps:
        solve = None
        solve_error: BaseException | None = None
        try:
            solve = implicit_step(
                current,
                time_step,
                energy,
                operator,
                energy_context,
                options,
            )
        except (torch.OutOfMemoryError, RuntimeError, FloatingPointError) as error:
            solve_error = error
        solve = require_global_solver_success(
            solve,
            solve_error,
            phase="forward",
            device=current.device,
        )
        evaluation = evaluate_residual(
            solve.state,
            current,
            time_step,
            energy,
            operator,
            energy_context,
        )
        gradient = evaluation.gonzalez.discrete_gradient
        skew_action = operator.apply_J(evaluation.gonzalez.midpoint, gradient)
        residual_norms.append(inner(evaluation.value, evaluation.value))
        chains.append(evaluation.gonzalez.chain_defect)
        skews.append(torch.abs(inner(gradient, skew_action)))
        current = solve.state
        states.append(current)
        solves.append(solve)
        energies.append(energy(current, energy_context))
    return ForwardResult(
        observations,
        initial,
        tuple(states),
        tuple(solves),
        tuple(energies),
        tuple(residual_norms),
        tuple(chains),
        tuple(skews),
    )
