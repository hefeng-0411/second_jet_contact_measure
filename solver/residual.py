"""Implicit Gonzalez residual over the structured tensor-ring state."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..profiling.nvtx import profile_range
from ..energy.total import EnergyContext, TotalEnergy
from ..metriplectic.operator import MetriplecticOperator
from .gonzalez import GonzalezData, gonzalez_data
from .structured_state import StructuredState, scale, subtract


@dataclass(frozen=True)
class ResidualEvaluation:
    value: StructuredState
    gonzalez: GonzalezData
    operator_gradient: StructuredState


@profile_range("P3 residual")
def evaluate_residual(
    state_plus: StructuredState,
    state_minus: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    *,
    gonzalez_epsilon: float = 1.0e-12,
    create_graph: bool = False,
) -> ResidualEvaluation:
    data = gonzalez_data(
        energy,
        state_minus,
        state_plus,
        context,
        epsilon=gonzalez_epsilon,
        create_graph=create_graph,
    )
    action = operator.apply_A(data.midpoint, data.discrete_gradient)
    value = subtract(
        subtract(state_plus, state_minus), scale(action, time_step)
    ).masked()
    return ResidualEvaluation(value, data, action)
