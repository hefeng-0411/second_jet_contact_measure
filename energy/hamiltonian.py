"""Local quadratic Hamiltonian regularity energy."""

from __future__ import annotations

import torch

from ..solver.structured_state import StructuredState


def hamiltonian_energy(
    state: StructuredState, pullback_metric: torch.Tensor | None = None
) -> torch.Tensor:
    r1, r2, r3 = state.layout.ranks
    gx = state.gx[..., :r1]
    differences = (
        (gx[:, :, :, 1:] - gx[:, :, :, :-1]).square().mean(dim=(1, 2, 3, 4)),
        (gx[:, :, 1:] - gx[:, :, :-1]).square().mean(dim=(1, 2, 3, 4)),
        (gx[:, 1:] - gx[:, :-1]).square().mean(dim=(1, 2, 3, 4)),
    )
    if pullback_metric is None:
        diagonal = torch.ones(
            (state.layout.batch_size, 3), dtype=state.dtype, device=state.device
        )
    else:
        metric = pullback_metric.to(device=state.device, dtype=state.dtype)
        if metric.shape == (3, 3):
            metric = metric.expand(state.layout.batch_size, 3, 3)
        cholesky = torch.linalg.cholesky(metric)
        identity = torch.eye(3, dtype=state.dtype, device=state.device).expand_as(metric)
        inverse = torch.cholesky_solve(identity, cholesky)
        diagonal = torch.diagonal(inverse, dim1=-2, dim2=-1)
    local = sum(
        diagonal[:, axis] * differences[axis] for axis in range(3)
    ).mean()
    factors = (
        state.gn[:, :, :r1, :r2].square().mean()
        + state.gb[:, :, :r2, :r3].square().mean()
        + state.ga[:, :, :r3].square().mean()
    )
    return 0.5 * (local + factors)
