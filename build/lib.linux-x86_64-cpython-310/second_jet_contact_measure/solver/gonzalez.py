"""Gonzalez discrete gradient and exact structured Jacobian actions."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..energy.total import (
    EnergyContext,
    TotalEnergy,
    first_variation,
    hessian_vector_product,
)
from .structured_state import (
    StructuredState,
    add,
    add_scaled,
    inner,
    midpoint,
    scale,
    subtract,
)


@dataclass(frozen=True)
class GonzalezData:
    delta: StructuredState
    midpoint: StructuredState
    midpoint_gradient: StructuredState
    gradient_plus: StructuredState
    gradient_minus: StructuredState
    hessian_delta: StructuredState
    r_plus: StructuredState
    r_minus: StructuredState
    a_plus: StructuredState
    a_minus: StructuredState
    discrete_gradient: StructuredState
    energy_plus: torch.Tensor
    energy_minus: torch.Tensor
    energy_remainder: torch.Tensor
    squared_delta: torch.Tensor
    alpha: torch.Tensor
    chain_defect: torch.Tensor


def gonzalez_data(
    energy: TotalEnergy,
    state_minus: StructuredState,
    state_plus: StructuredState,
    context: EnergyContext | None = None,
    *,
    epsilon: float = 1.0e-12,
    create_graph: bool = False,
) -> GonzalezData:
    if epsilon <= 0:
        raise ValueError("Gonzalez epsilon must be positive")
    delta = subtract(state_plus, state_minus)
    center = midpoint(state_plus, state_minus)
    energy_plus = energy(state_plus, context)
    energy_minus = energy(state_minus, context)
    h = first_variation(energy, center, context, create_graph=True)
    gradient_plus = first_variation(
        energy, state_plus, context, create_graph=create_graph
    )
    gradient_minus = first_variation(
        energy, state_minus, context, create_graph=create_graph
    )
    hessian_delta = hessian_vector_product(
        energy, center, delta, context, create_graph=create_graph
    )
    squared_delta = inner(delta, delta) + epsilon
    energy_remainder = (
        energy_plus - energy_minus - inner(h, delta)
    )
    alpha = energy_remainder / squared_delta
    discrete = add_scaled(h, delta, alpha).masked()
    r_plus = subtract(
        subtract(gradient_plus, h), scale(hessian_delta, 0.5)
    )
    r_minus = subtract(
        subtract(h, gradient_minus), scale(hessian_delta, 0.5)
    )
    denominator = squared_delta.square()
    a_plus = scale(
        subtract(scale(r_plus, squared_delta), scale(delta, 2.0 * energy_remainder)),
        1.0 / denominator,
    ).masked()
    a_minus = scale(
        add(scale(r_minus, squared_delta), scale(delta, 2.0 * energy_remainder)),
        1.0 / denominator,
    ).masked()
    chain_defect = torch.abs(
        inner(discrete, delta) - (energy_plus - energy_minus)
    )
    return GonzalezData(
        delta,
        center,
        h,
        gradient_plus,
        gradient_minus,
        hessian_delta,
        r_plus,
        r_minus,
        a_plus,
        a_minus,
        discrete,
        energy_plus,
        energy_minus,
        energy_remainder,
        squared_delta,
        alpha,
        chain_defect,
    )


def apply_discrete_gradient_plus(
    energy: TotalEnergy,
    data: GonzalezData,
    direction: StructuredState,
    context: EnergyContext | None = None,
    *,
    create_graph: bool = False,
) -> StructuredState:
    hessian = hessian_vector_product(
        energy,
        data.midpoint,
        direction,
        context,
        create_graph=create_graph,
    )
    result = add(
        add(scale(hessian, 0.5), scale(direction, data.alpha)),
        scale(data.delta, inner(data.a_plus, direction)),
    )
    return result.masked()


def apply_discrete_gradient_minus(
    energy: TotalEnergy,
    data: GonzalezData,
    direction: StructuredState,
    context: EnergyContext | None = None,
    *,
    create_graph: bool = False,
) -> StructuredState:
    hessian = hessian_vector_product(
        energy,
        data.midpoint,
        direction,
        context,
        create_graph=create_graph,
    )
    result = add(
        subtract(scale(hessian, 0.5), scale(direction, data.alpha)),
        scale(data.delta, inner(data.a_minus, direction)),
    )
    return result.masked()
