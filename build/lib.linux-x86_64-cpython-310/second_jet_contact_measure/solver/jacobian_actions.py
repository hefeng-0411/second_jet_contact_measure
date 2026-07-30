"""Exact matrix-free residual Jacobian and adjoint actions."""

from __future__ import annotations

import torch

from ..energy.total import EnergyContext, TotalEnergy
from ..metriplectic.operator import MetriplecticOperator
from .gonzalez import (
    apply_discrete_gradient_minus,
    apply_discrete_gradient_plus,
    gonzalez_data,
)
from .residual import evaluate_residual
from .structured_state import (
    StructuredState,
    add,
    from_cores,
    inner,
    scale,
    subtract,
)


def apply_F_plus(
    state_plus: StructuredState,
    state_minus: StructuredState,
    direction: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    *,
    gonzalez_epsilon: float = 1.0e-12,
    create_graph: bool = False,
) -> StructuredState:
    data = gonzalez_data(
        energy,
        state_minus,
        state_plus,
        context,
        epsilon=gonzalez_epsilon,
        create_graph=create_graph,
    )
    derivative_operator = operator.directional_A(
        data.midpoint,
        direction,
        data.discrete_gradient,
        create_graph=create_graph,
    )
    derivative_gradient = apply_discrete_gradient_plus(
        energy, data, direction, context, create_graph=create_graph
    )
    total = add(
        scale(derivative_operator, 0.5),
        operator.apply_A(data.midpoint, derivative_gradient),
    )
    return subtract(direction, scale(total, time_step)).masked()


def apply_F_minus(
    state_plus: StructuredState,
    state_minus: StructuredState,
    direction: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    *,
    gonzalez_epsilon: float = 1.0e-12,
    create_graph: bool = False,
) -> StructuredState:
    data = gonzalez_data(
        energy,
        state_minus,
        state_plus,
        context,
        epsilon=gonzalez_epsilon,
        create_graph=create_graph,
    )
    derivative_operator = operator.directional_A(
        data.midpoint,
        direction,
        data.discrete_gradient,
        create_graph=create_graph,
    )
    derivative_gradient = apply_discrete_gradient_minus(
        energy, data, direction, context, create_graph=create_graph
    )
    total = add(
        scale(derivative_operator, 0.5),
        operator.apply_A(data.midpoint, derivative_gradient),
    )
    return subtract(scale(direction, -1.0), scale(total, time_step)).masked()


def _residual_vjp(
    state_plus: StructuredState,
    state_minus: StructuredState,
    cotangent: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None,
    *,
    with_respect_to_plus: bool,
    gonzalez_epsilon: float,
) -> StructuredState:
    plus = StructuredState(
        state_plus.layout,
        *(core.detach().requires_grad_(True) for core in state_plus.cores),
    )
    minus = StructuredState(
        state_minus.layout,
        *(core.detach().requires_grad_(True) for core in state_minus.cores),
    )
    residual = evaluate_residual(
        plus,
        minus,
        time_step,
        energy,
        operator,
        context,
        gonzalez_epsilon=gonzalez_epsilon,
        create_graph=True,
    ).value
    scalar = inner(residual, cotangent)
    inputs = plus.cores if with_respect_to_plus else minus.cores
    gradients = torch.autograd.grad(scalar, inputs, create_graph=False)
    return from_cores(state_plus.layout, gradients).masked()


def apply_F_plus_adjoint(
    state_plus: StructuredState,
    state_minus: StructuredState,
    cotangent: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    *,
    gonzalez_epsilon: float = 1.0e-12,
) -> StructuredState:
    return _residual_vjp(
        state_plus,
        state_minus,
        cotangent,
        time_step,
        energy,
        operator,
        context,
        with_respect_to_plus=True,
        gonzalez_epsilon=gonzalez_epsilon,
    )


def apply_F_minus_adjoint(
    state_plus: StructuredState,
    state_minus: StructuredState,
    cotangent: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    *,
    gonzalez_epsilon: float = 1.0e-12,
) -> StructuredState:
    return _residual_vjp(
        state_plus,
        state_minus,
        cotangent,
        time_step,
        energy,
        operator,
        context,
        with_respect_to_plus=False,
        gonzalez_epsilon=gonzalez_epsilon,
    )
