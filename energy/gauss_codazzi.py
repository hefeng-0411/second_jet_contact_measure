"""Local Gauss–Codazzi and normal-compatibility integrals."""

from __future__ import annotations

import torch

from ..solver.structured_state import StructuredState


def _central(value: torch.Tensor, axis: int) -> torch.Tensor:
    front = [slice(None)] * value.ndim
    back = [slice(None)] * value.ndim
    front[axis] = slice(2, None)
    back[axis] = slice(None, -2)
    return 0.5 * (value[tuple(front)] - value[tuple(back)])


def _pullback_inverse(
    state: StructuredState, pullback_metric: torch.Tensor | None
) -> torch.Tensor:
    if pullback_metric is None:
        return torch.eye(
            3, dtype=state.dtype, device=state.device
        ).expand(state.layout.batch_size, 3, 3)
    metric = pullback_metric.to(device=state.device, dtype=state.dtype)
    if metric.shape == (3, 3):
        metric = metric.expand(state.layout.batch_size, 3, 3)
    if metric.shape != (state.layout.batch_size, 3, 3):
        raise ValueError("pullback metric must be [3,3] or [B,3,3]")
    cholesky = torch.linalg.cholesky(metric)
    identity = torch.eye(3, dtype=state.dtype, device=state.device).expand_as(metric)
    return torch.cholesky_solve(identity, cholesky)


def gauss_codazzi_energy(
    state: StructuredState, pullback_metric: torch.Tensor | None = None
) -> torch.Tensor:
    """Penalize discrete Gauss, Codazzi, and projected-normal defects."""
    r1, r2, r3 = state.layout.ranks
    spatial = state.gx[..., :r1].mean(dim=-1)
    interior = spatial[:, 1:-1, 1:-1, 1:-1]
    dx = _central(spatial[:, 1:-1, 1:-1, :], 3)
    dy = _central(spatial[:, 1:-1, :, 1:-1], 2)
    dz = _central(spatial[:, :, 1:-1, 1:-1], 1)
    hxx = (
        spatial[:, 1:-1, 1:-1, 2:]
        - 2.0 * interior
        + spatial[:, 1:-1, 1:-1, :-2]
    )
    hyy = (
        spatial[:, 1:-1, 2:, 1:-1]
        - 2.0 * interior
        + spatial[:, 1:-1, :-2, 1:-1]
    )
    hxy = 0.25 * (
        spatial[:, 1:-1, 2:, 2:]
        - spatial[:, 1:-1, 2:, :-2]
        - spatial[:, 1:-1, :-2, 2:]
        + spatial[:, 1:-1, :-2, :-2]
    )
    metric_inverse = _pullback_inverse(state, pullback_metric)
    area_weight = (
        metric_inverse[:, 0, 0] * metric_inverse[:, 1, 1]
        - metric_inverse[:, 0, 1].square()
    )
    intrinsic = (
        hxx * hyy - hxy.square()
    ) * area_weight[:, None, None, None]
    curvature_modes = state.gb[:, :3, :r2, :r3].mean(dim=(-1, -2))
    if curvature_modes.shape[1] < 3:
        curvature_modes = torch.cat(
            (
                curvature_modes,
                torch.zeros(
                    (curvature_modes.shape[0], 3 - curvature_modes.shape[1]),
                    dtype=curvature_modes.dtype,
                    device=curvature_modes.device,
                ),
            ),
            dim=1,
        )
    b11, b12, b22 = curvature_modes.unbind(dim=1)
    wedge = b11 * b22 - b12.square()
    gauss = (intrinsic - wedge[:, None, None, None]).square().mean()
    gb_difference = state.gb[:, 1:, :r2, :r3] - state.gb[:, :-1, :r2, :r3]
    codazzi = gb_difference.square().mean()
    normal_modes = state.gn[:, :, :r1, :r2]
    projected_normal = normal_modes.square().mean(dim=(1, 2, 3))
    tangent_measure = (
        metric_inverse[:, 0, 0] * dx.square().mean(dim=(1, 2, 3))
        + metric_inverse[:, 1, 1] * dy.square().mean(dim=(1, 2, 3))
        + metric_inverse[:, 2, 2] * dz.square().mean(dim=(1, 2, 3))
    )
    compatibility = (projected_normal + tangent_measure - 1.0).square().mean()
    return gauss + codazzi + compatibility
