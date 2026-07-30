"""Cholesky-based local metric barrier and validity test."""

from __future__ import annotations

import torch
import torch.nn.functional as functional

from ..solver.structured_state import StructuredState


def induced_metric(state: StructuredState, epsilon: float) -> torch.Tensor:
    if epsilon <= 0:
        raise ValueError("metric epsilon must be positive")
    channels = state.gx[..., :3]
    l11 = functional.softplus(channels[..., 0]) + 0.25
    l21 = 0.1 * torch.tanh(channels[..., 1])
    l22 = functional.softplus(channels[..., 2]) + 0.25
    lower = torch.zeros(
        (*channels.shape[:-1], 2, 2),
        dtype=channels.dtype,
        device=channels.device,
    )
    lower[..., 0, 0] = l11
    lower[..., 1, 0] = l21
    lower[..., 1, 1] = l22
    eye = torch.eye(2, dtype=channels.dtype, device=channels.device)
    return (lower @ lower.transpose(-1, -2) + epsilon * eye).contiguous()


def metric_barrier_energy(
    state: StructuredState,
    epsilon: float,
    reference_metric: torch.Tensor | None = None,
) -> torch.Tensor:
    metric = induced_metric(state, epsilon)
    shifted = metric - epsilon * torch.eye(
        2, dtype=metric.dtype, device=metric.device
    )
    cholesky = torch.linalg.cholesky(shifted)
    barrier = -2.0 * torch.log(
        torch.diagonal(cholesky, dim1=-2, dim2=-1)
    ).sum(dim=-1).mean()
    if reference_metric is None:
        return barrier
    reference = reference_metric.to(device=metric.device, dtype=metric.dtype)
    reference = torch.broadcast_to(reference, metric.shape)
    # The reference mismatch uses a solve against g rather than an inverse.
    solved = torch.cholesky_solve(reference, cholesky)
    return barrier + 0.5 * (solved - torch.eye(
        2, dtype=metric.dtype, device=metric.device
    )).square().mean()


def metric_is_valid(state: StructuredState, epsilon: float) -> bool:
    with torch.no_grad():
        metric = induced_metric(state, epsilon)
        shifted = metric - epsilon * torch.eye(
            2, dtype=metric.dtype, device=metric.device
        )
        _, info = torch.linalg.cholesky_ex(shifted)
        return bool((info == 0).all() and torch.isfinite(metric).all())
