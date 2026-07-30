"""Frozen local block-Jacobi projection of the Protocol 3 preconditioner."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..energy.total import EnergyContext, TotalEnergy, hessian_vector_product
from ..metriplectic.operator import MetriplecticOperator
from .structured_state import StructuredState, from_cores


@dataclass(frozen=True)
class FrozenLocalPreconditioner:
    """Diagonal block projection of ``I-dt/2 A_m H_m``."""

    inverse_diagonal: StructuredState
    spatial_tile: tuple[int, int, int]

    def apply(self, vector: StructuredState) -> StructuredState:
        gx = torch.empty_like(vector.gx)
        tile_z, tile_y, tile_x = self.spatial_tile
        _, nz, ny, nx, _ = vector.gx.shape
        for z0 in range(0, nz, tile_z):
            for y0 in range(0, ny, tile_y):
                for x0 in range(0, nx, tile_x):
                    block = (
                        slice(None),
                        slice(z0, min(z0 + tile_z, nz)),
                        slice(y0, min(y0 + tile_y, ny)),
                        slice(x0, min(x0 + tile_x, nx)),
                        slice(None),
                    )
                    gx[block] = (
                        vector.gx[block] * self.inverse_diagonal.gx[block]
                    )
        return from_cores(
            vector.layout,
            (
                gx,
                vector.gn * self.inverse_diagonal.gn,
                vector.gb * self.inverse_diagonal.gb,
                vector.ga * self.inverse_diagonal.ga,
            ),
        ).masked()


def build_frozen_preconditioner(
    state: StructuredState,
    time_step: torch.Tensor | float,
    energy: TotalEnergy,
    operator: MetriplecticOperator,
    context: EnergyContext | None = None,
    *,
    spatial_tile: tuple[int, int, int] = (4, 4, 4),
) -> FrozenLocalPreconditioner:
    if len(spatial_tile) != 3 or any(size <= 0 for size in spatial_tile):
        raise ValueError("spatial tile dimensions must be positive")
    unit = from_cores(
        state.layout, tuple(torch.ones_like(core) for core in state.cores)
    ).masked()
    hessian_unit = hessian_vector_product(energy, state, unit, context)
    frozen_action = operator.apply_A(state, hessian_unit)
    inverse = from_cores(
        state.layout,
        tuple(
            torch.reciprocal(1.0 + 0.5 * float(time_step) * core.abs())
            for core in frozen_action.cores
        ),
    ).masked()
    return FrozenLocalPreconditioner(inverse, spatial_tile)
