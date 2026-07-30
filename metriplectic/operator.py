"""Combined state-dependent local metriplectic operator."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..profiling.nvtx import profile_range
from .dissipation import apply_m as dissipative_action
from .skew import apply_j as skew_action
from .skew import apply_j_adjoint as skew_adjoint_action
from ..solver.structured_state import (
    StructuredState,
    add,
    from_cores,
    scale,
    subtract,
)


@dataclass(frozen=True)
class OperatorConfig:
    skew_scale: float = 0.05
    lower_scale: float = 0.03
    diagonal_raw: float = -1.5
    epsilon_l: float = 1.0e-3
    epsilon_m: float = 1.0e-4
    spatial_halo: int = 1

    def validate(self) -> None:
        if self.epsilon_l <= 0 or self.epsilon_m <= 0:
            raise ValueError("operator coercivity epsilons must be positive")
        if self.spatial_halo != 1:
            raise ValueError("Protocol 3 local operator requires one complete halo")


class MetriplecticOperator:
    """Matrix-free ``J-M`` with exact local adjoints."""

    def __init__(self, config: OperatorConfig | None = None) -> None:
        self.config = config or OperatorConfig()
        self.config.validate()

    @profile_range("P3 J action")
    def apply_J(
        self, state: StructuredState, vector: StructuredState
    ) -> StructuredState:
        return skew_action(state, vector, self.config.skew_scale)

    def apply_J_adjoint(
        self, state: StructuredState, vector: StructuredState
    ) -> StructuredState:
        return skew_adjoint_action(state, vector, self.config.skew_scale)

    @profile_range("P3 M action")
    def apply_M(
        self, state: StructuredState, vector: StructuredState
    ) -> StructuredState:
        return dissipative_action(
            state,
            vector,
            diagonal_raw=self.config.diagonal_raw,
            lower_scale=self.config.lower_scale,
            epsilon_l=self.config.epsilon_l,
            epsilon_m=self.config.epsilon_m,
        )

    def apply_A(
        self, state: StructuredState, vector: StructuredState
    ) -> StructuredState:
        return subtract(self.apply_J(state, vector), self.apply_M(state, vector))

    def apply_A_adjoint(
        self, state: StructuredState, vector: StructuredState
    ) -> StructuredState:
        return subtract(
            self.apply_J_adjoint(state, vector), self.apply_M(state, vector)
        )

    def directional_A(
        self,
        state: StructuredState,
        state_direction: StructuredState,
        vector: StructuredState,
        *,
        create_graph: bool = False,
    ) -> StructuredState:
        """Return ``D A(state)[state_direction] vector`` without a Jacobian."""

        def action(*cores: torch.Tensor):
            current = from_cores(state.layout, cores)
            return self.apply_A(current, vector).cores

        _, tangent = torch.autograd.functional.jvp(
            action,
            state.cores,
            state_direction.cores,
            create_graph=create_graph,
            strict=False,
        )
        return from_cores(state.layout, tangent).masked()

    def coercivity_floor(self) -> float:
        return self.config.epsilon_m
