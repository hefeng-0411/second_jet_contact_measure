"""Conditioning-only second-jet observation energy."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..basis.bspline import BSplineSupport
from ..errors import TensorLayoutError
from ..solver.structured_state import StructuredState
from ..tensor_ring.contraction import RingBasisInputs, _contract_raw_cores


@dataclass(frozen=True)
class ConditioningObservation:
    """Observed render jets and deterministic conditioning quadrature."""

    inputs: RingBasisInputs
    target_jets: torch.Tensor
    validity_mask: torch.Tensor
    quadrature_weights: torch.Tensor
    derivative_weights: torch.Tensor
    robust_delta: float = 1.0e-2
    view_role: str = "conditioning"

    def validate(self) -> None:
        count = self.inputs.batch_indices.shape[0]
        if self.view_role != "conditioning":
            raise ValueError("evaluation/full views may not enter observation energy")
        if self.target_jets.ndim != 2 or self.target_jets.shape[0] != count:
            raise TensorLayoutError("observation target_jets must be [Q,K]")
        if not 1 <= self.target_jets.shape[1] <= 10:
            raise TensorLayoutError("observation supports derivative orders through two")
        if self.validity_mask.shape != (count,):
            raise TensorLayoutError("observation validity mask must be [Q]")
        if self.quadrature_weights.shape != (count,):
            raise TensorLayoutError("observation quadrature weights must be [Q]")
        if self.derivative_weights.shape != (self.target_jets.shape[1],):
            raise TensorLayoutError("observation derivative weights must be [K]")
        if self.robust_delta <= 0:
            raise ValueError("robust_delta must be positive")


def _replace_spatial_values(
    source: BSplineSupport, values: torch.Tensor
) -> BSplineSupport:
    return BSplineSupport(
        source.indices,
        values.contiguous(),
        source.first,
        source.second,
        source.lattice_shape,
    )


def render_density_jets(
    state: StructuredState,
    inputs: RingBasisInputs,
    *,
    log_min: float = -20.0,
    log_max: float = 20.0,
) -> torch.Tensor:
    """Evaluate density value, gradient, and symmetric Hessian components."""
    spatial = inputs.spatial
    basis_values = (
        spatial.first[..., 0],
        spatial.first[..., 1],
        spatial.first[..., 2],
        spatial.first[..., 3],
        spatial.second[..., 0],
        spatial.second[..., 1],
        spatial.second[..., 2],
        spatial.second[..., 3],
        spatial.second[..., 4],
        spatial.second[..., 5],
    )
    log_jets = []
    for values in basis_values:
        current_inputs = RingBasisInputs(
            inputs.batch_indices,
            _replace_spatial_values(spatial, values.float()),
            inputs.normal,
            inputs.curvature,
            inputs.appearance,
        )
        log_jets.append(
            _contract_raw_cores(state.layout, *state.cores, current_inputs).log_density
        )
    u0 = log_jets[0]
    density = torch.exp(u0.float().clamp(log_min, log_max))
    first = [density * log_jets[index] for index in range(1, 4)]
    pairs = ((1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (3, 3))
    second = [
        density * (log_jets[4 + index] + log_jets[left] * log_jets[right])
        for index, (left, right) in enumerate(pairs)
    ]
    return torch.stack((density, *first, *second), dim=1).contiguous()


def observation_energy(
    state: StructuredState,
    observations: tuple[ConditioningObservation, ...],
) -> torch.Tensor:
    total = torch.zeros((), device=state.device, dtype=torch.float32)
    for observation in observations:
        observation.validate()
        jets = render_density_jets(state, observation.inputs)
        count = observation.target_jets.shape[1]
        residual = jets[:, :count] - observation.target_jets.float()
        robust = torch.sqrt(
            residual.square() + observation.robust_delta**2
        ) - observation.robust_delta
        weights = (
            observation.validity_mask.float()
            * observation.quadrature_weights.float()
        )
        total = total + torch.sum(
            robust
            * observation.derivative_weights.float()[None]
            * weights[:, None]
        )
    return total
