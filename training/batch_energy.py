"""Batch-additive Protocol 5 wrapper over the immutable Protocol 3 energy."""

from __future__ import annotations

from ..energy.total import EnergyComponents, EnergyContext, TotalEnergy
from ..solver.structured_state import StructuredState


class BatchAdditiveEnergy(TotalEnergy):
    def __init__(self, base: TotalEnergy) -> None:
        super().__init__(base.weights, metric_epsilon=base.metric_epsilon)
        self.base = base

    def components(
        self,
        state: StructuredState,
        context: EnergyContext | None = None,
    ) -> EnergyComponents:
        components = self.base.components(state, context)
        batch = state.layout.batch_size
        observation = components.observation
        gauss_codazzi = components.gauss_codazzi * batch
        metric = components.metric * batch
        curvature = components.curvature * batch
        appearance = components.appearance * batch
        feature_anchor = components.feature_anchor * batch
        structure_anchor = components.structure_anchor * batch
        hamiltonian = components.hamiltonian * batch
        weights = self.weights
        total = (
            weights.observation * observation
            + weights.gauss_codazzi * gauss_codazzi
            + weights.metric * metric
            + weights.curvature * curvature
            + weights.appearance * appearance
            + weights.feature_anchor * feature_anchor
            + weights.structure_anchor * structure_anchor
            + weights.hamiltonian * hamiltonian
        )
        return EnergyComponents(
            observation,
            gauss_codazzi,
            metric,
            curvature,
            appearance,
            feature_anchor,
            structure_anchor,
            hamiltonian,
            total,
        )

    def metric_valid(self, state: StructuredState) -> bool:
        return self.base.metric_valid(state)
