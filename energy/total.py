"""Weighted total energy, first variation, and matrix-free Hessian action."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..profiling.nvtx import profile_range
from .anchors import anchor_energy
from .appearance import appearance_energy
from .curvature import curvature_energy
from .gauss_codazzi import gauss_codazzi_energy
from .hamiltonian import hamiltonian_energy
from .metric_barrier import metric_barrier_energy, metric_is_valid
from .observation import ConditioningObservation, observation_energy
from ..solver.structured_state import StructuredState, from_cores, inner


@dataclass(frozen=True)
class EnergyWeights:
    observation: float = 1.0
    gauss_codazzi: float = 1.0e-2
    metric: float = 1.0e-3
    curvature: float = 1.0e-3
    appearance: float = 1.0e-3
    feature_anchor: float = 1.0e-2
    structure_anchor: float = 1.0e-2
    hamiltonian: float = 1.0e-3


@dataclass(frozen=True)
class EnergyContext:
    observations: tuple[ConditioningObservation, ...] = ()
    pullback_metric: torch.Tensor | None = None
    surface_metric_reference: torch.Tensor | None = None
    feature_target: torch.Tensor | None = None
    feature_validity: torch.Tensor | None = None
    structure_target: torch.Tensor | None = None
    structure_validity: torch.Tensor | None = None


@dataclass(frozen=True)
class EnergyComponents:
    observation: torch.Tensor
    gauss_codazzi: torch.Tensor
    metric: torch.Tensor
    curvature: torch.Tensor
    appearance: torch.Tensor
    feature_anchor: torch.Tensor
    structure_anchor: torch.Tensor
    hamiltonian: torch.Tensor
    total: torch.Tensor


class TotalEnergy:
    """Direct sum of all Protocol 3 local energy terms."""

    def __init__(
        self,
        weights: EnergyWeights | None = None,
        *,
        metric_epsilon: float = 1.0e-4,
    ) -> None:
        self.weights = weights or EnergyWeights()
        self.metric_epsilon = metric_epsilon

    @profile_range("P3 energy")
    def components(
        self, state: StructuredState, context: EnergyContext | None = None
    ) -> EnergyComponents:
        context = context or EnergyContext()
        terms = (
            observation_energy(state, context.observations),
            gauss_codazzi_energy(state, context.pullback_metric),
            metric_barrier_energy(
                state, self.metric_epsilon, context.surface_metric_reference
            ),
            curvature_energy(state),
            appearance_energy(state),
            anchor_energy(state, context.feature_target, context.feature_validity),
            anchor_energy(
                state, context.structure_target, context.structure_validity
            ),
            hamiltonian_energy(state, context.pullback_metric),
        )
        weights = (
            self.weights.observation,
            self.weights.gauss_codazzi,
            self.weights.metric,
            self.weights.curvature,
            self.weights.appearance,
            self.weights.feature_anchor,
            self.weights.structure_anchor,
            self.weights.hamiltonian,
        )
        total = sum(weight * term for weight, term in zip(weights, terms))
        return EnergyComponents(*terms, total)

    def __call__(
        self, state: StructuredState, context: EnergyContext | None = None
    ) -> torch.Tensor:
        return self.components(state, context).total

    def metric_valid(self, state: StructuredState) -> bool:
        return metric_is_valid(state, self.metric_epsilon)


def _differentiable_state(state: StructuredState) -> StructuredState:
    if all(core.requires_grad for core in state.cores):
        return state
    return StructuredState(
        state.layout,
        *(core.detach().requires_grad_(True) for core in state.cores),
    )


@profile_range("P3 gradient")
def first_variation(
    energy: TotalEnergy,
    state: StructuredState,
    context: EnergyContext | None = None,
    *,
    create_graph: bool = False,
) -> StructuredState:
    differentiable = _differentiable_state(state)
    value = energy(differentiable, context)
    gradients = torch.autograd.grad(
        value,
        differentiable.cores,
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return from_cores(state.layout, gradients).masked()


@profile_range("P3 HVP")
def hessian_vector_product(
    energy: TotalEnergy,
    state: StructuredState,
    direction: StructuredState,
    context: EnergyContext | None = None,
    *,
    create_graph: bool = False,
) -> StructuredState:
    differentiable = _differentiable_state(state)
    gradient = first_variation(
        energy, differentiable, context, create_graph=True
    )
    directional_scalar = inner(gradient, direction)
    products = torch.autograd.grad(
        directional_scalar,
        differentiable.cores,
        create_graph=create_graph,
        retain_graph=create_graph,
    )
    return from_cores(state.layout, products).masked()
