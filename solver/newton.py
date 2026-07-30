"""Deterministic Newton–Krylov solve of the implicit Gonzalez residual."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..profiling.nvtx import profile_range
from ..energy.total import EnergyContext, TotalEnergy, first_variation
from ..metriplectic.operator import MetriplecticOperator
from .gmres import GMRESResult, gmres
from .jacobian_actions import apply_F_plus
from .preconditioner import build_frozen_preconditioner
from .residual import ResidualEvaluation, evaluate_residual
from .structured_state import (
    StructuredState,
    add_scaled,
    norm,
    scale,
)


@dataclass(frozen=True)
class NewtonOptions:
    tolerance: float = 1.0e-6
    max_iterations: int = 10
    line_search_levels: int = 8
    energy_tolerance: float = 1.0e-6
    gonzalez_epsilon: float = 1.0e-12
    gmres_tolerance: float = 1.0e-7
    gmres_restart: int = 20
    gmres_max_iterations: int = 80
    spatial_tile: tuple[int, int, int] = (4, 4, 4)


@dataclass(frozen=True)
class NewtonIteration:
    iteration: int
    residual_norm: float
    step_scale: float
    gmres_iterations: int
    energy: float


@dataclass(frozen=True)
class NewtonResult:
    state: StructuredState
    converged: bool
    iterations: int
    residual_norm: float
    energy_before: float
    energy_after: float
    chain_defect: float
    skew_defect: float
    dissipation: float
    history: tuple[NewtonIteration, ...]


def initial_predictor(
    state_minus: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
) -> StructuredState:
    gradient = first_variation(energy, state_minus, context)
    return add_scaled(
        state_minus, operator.apply_A(state_minus, gradient), time_step
    ).masked()


@profile_range("P3 Newton")
def implicit_newton_step(
    state_minus: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    options: NewtonOptions | None = None,
) -> NewtonResult:
    options = options or NewtonOptions()
    if float(time_step) <= 0:
        raise ValueError("time_step must be positive")
    energy_before_tensor = energy(state_minus, context)
    energy_before = float(energy_before_tensor.detach())
    state_plus = initial_predictor(
        state_minus, time_step, energy, operator, context
    ).detach()
    history: list[NewtonIteration] = []
    converged = False
    evaluation: ResidualEvaluation | None = None
    for iteration in range(options.max_iterations + 1):
        with torch.enable_grad():
            evaluation = evaluate_residual(
                state_plus,
                state_minus,
                time_step,
                energy,
                operator,
                context,
                gonzalez_epsilon=options.gonzalez_epsilon,
            )
        residual_norm = float(norm(evaluation.value))
        if residual_norm <= options.tolerance:
            converged = True
            break
        if iteration == options.max_iterations:
            break
        preconditioner = build_frozen_preconditioner(
            evaluation.gonzalez.midpoint,
            time_step,
            energy,
            operator,
            context,
            spatial_tile=options.spatial_tile,
        )

        def linear_action(direction: StructuredState) -> StructuredState:
            with torch.enable_grad():
                exact = apply_F_plus(
                    state_plus,
                    state_minus,
                    direction,
                    time_step,
                    energy,
                    operator,
                    context,
                    gonzalez_epsilon=options.gonzalez_epsilon,
                )
            return preconditioner.apply(exact)

        right_hand_side = preconditioner.apply(scale(evaluation.value, -1.0))
        krylov: GMRESResult = gmres(
            linear_action,
            right_hand_side,
            tolerance=options.gmres_tolerance,
            restart=options.gmres_restart,
            max_iterations=options.gmres_max_iterations,
        )
        if not krylov.converged:
            break
        accepted = False
        accepted_scale = 0.0
        for level in range(options.line_search_levels + 1):
            candidate_scale = 2.0 ** (-level)
            candidate = add_scaled(
                state_plus, krylov.solution, candidate_scale
            ).masked().detach()
            if not energy.metric_valid(candidate):
                continue
            with torch.enable_grad():
                candidate_evaluation = evaluate_residual(
                    candidate,
                    state_minus,
                    time_step,
                    energy,
                    operator,
                    context,
                    gonzalez_epsilon=options.gonzalez_epsilon,
                )
            candidate_norm = float(norm(candidate_evaluation.value))
            candidate_energy = float(energy(candidate, context).detach())
            if (
                candidate_norm < residual_norm
                and candidate_energy <= energy_before + options.energy_tolerance
            ):
                state_plus = candidate
                evaluation = candidate_evaluation
                accepted = True
                accepted_scale = candidate_scale
                history.append(
                    NewtonIteration(
                        iteration,
                        candidate_norm,
                        candidate_scale,
                        krylov.iterations,
                        candidate_energy,
                    )
                )
                break
        if not accepted:
            break
    if evaluation is None:
        raise RuntimeError("Newton residual was not evaluated")
    final_evaluation = evaluate_residual(
        state_plus,
        state_minus,
        time_step,
        energy,
        operator,
        context,
        gonzalez_epsilon=options.gonzalez_epsilon,
    )
    final_norm = float(norm(final_evaluation.value))
    energy_after = float(energy(state_plus, context).detach())
    gradient = final_evaluation.gonzalez.discrete_gradient
    skew = operator.apply_J(
        final_evaluation.gonzalez.midpoint, gradient
    )
    dissipative = operator.apply_M(
        final_evaluation.gonzalez.midpoint, gradient
    )
    from .structured_state import inner

    skew_defect = float(torch.abs(inner(gradient, skew)).detach())
    dissipation = float(inner(gradient, dissipative).detach())
    converged = (
        converged
        and final_norm <= options.tolerance
        and energy_after <= energy_before + options.energy_tolerance
        and energy.metric_valid(state_plus)
    )
    return NewtonResult(
        state_plus.masked(),
        converged,
        len(history),
        final_norm,
        energy_before,
        energy_after,
        float(final_evaluation.gonzalez.chain_defect.detach()),
        skew_defect,
        dissipation,
        tuple(history),
    )
