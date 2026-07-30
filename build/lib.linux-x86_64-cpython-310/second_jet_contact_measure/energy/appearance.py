"""Appearance-core smoothness without a conventional decoder."""

from __future__ import annotations

from ..solver.structured_state import StructuredState


def appearance_energy(state: StructuredState):
    r3 = state.layout.ranks[2]
    values = state.ga[:, :, :r3]
    magnitude = values.square().mean()
    variation = (values[:, 1:] - values[:, :-1]).square().mean()
    return magnitude + variation
