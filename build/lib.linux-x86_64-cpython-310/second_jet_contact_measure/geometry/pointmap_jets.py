"""Deterministic first and second pixel derivatives of normalized point maps."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as functional

from ..errors import TensorLayoutError


@dataclass(frozen=True)
class PointMapJets:
    """Point map with ``u/v`` first and second derivatives."""

    points: torch.Tensor
    tangent_u: torch.Tensor
    tangent_v: torch.Tensor
    second_uu: torch.Tensor
    second_uv: torch.Tensor
    second_vv: torch.Tensor
    validity_mask: torch.Tensor


def _neighbors(source: torch.Tensor, axis: int) -> tuple[torch.Tensor, torch.Tensor]:
    if axis == -2:
        previous = torch.cat((source[..., :1, :, :], source[..., :-1, :, :]), dim=-3)
        following = torch.cat((source[..., 1:, :, :], source[..., -1:, :, :]), dim=-3)
    elif axis == -1:
        previous = torch.cat((source[..., :, :1, :], source[..., :, :-1, :]), dim=-2)
        following = torch.cat((source[..., :, 1:, :], source[..., :, -1:, :]), dim=-2)
    else:
        raise ValueError("axis must select point-map row or column")
    return previous, following


def _expand_validity(validity: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    target_shape = points.shape[:-1]
    mask = validity.to(device=points.device, dtype=torch.bool)
    while mask.ndim < len(target_shape):
        mask = mask.unsqueeze(-1)
    try:
        return mask.expand(target_shape).contiguous()
    except RuntimeError as exc:
        raise TensorLayoutError(
            f"tensor=validity; observed shape={tuple(validity.shape)}; "
            f"required broadcastable to {target_shape}"
        ) from exc


def pointmap_jets(
    points_normalized: torch.Tensor,
    validity_mask: torch.Tensor | None = None,
) -> PointMapJets:
    """Compute centered derivatives with a strict valid 3x3 stencil mask."""
    if (
        points_normalized.ndim < 3
        or points_normalized.shape[-1] != 3
        or not points_normalized.dtype.is_floating_point
    ):
        raise TensorLayoutError(
            f"tensor=points_normalized; observed shape={tuple(points_normalized.shape)}, "
            f"dtype={points_normalized.dtype}; required floating [...,H,W,3]"
        )
    source = points_normalized.float().contiguous()
    left, right = _neighbors(source, -1)
    upper, lower = _neighbors(source, -2)
    tangent_u = 0.5 * (right - left)
    tangent_v = 0.5 * (lower - upper)
    second_uu = right - 2.0 * source + left
    second_vv = lower - 2.0 * source + upper
    upper_u, lower_u = _neighbors(tangent_u, -2)
    second_uv = 0.5 * (lower_u - upper_u)
    finite = torch.isfinite(source).all(dim=-1)
    valid = finite if validity_mask is None else finite & _expand_validity(
        validity_mask, source
    )
    height, width = source.shape[-3:-1]
    flattened = valid.reshape(-1, 1, height, width).float()
    stencil_valid = (
        functional.avg_pool2d(
            flattened,
            kernel_size=3,
            stride=1,
            padding=1,
            count_include_pad=True,
        )
        == 1.0
    ).reshape(valid.shape)
    mask = stencil_valid[..., None]
    return PointMapJets(
        source,
        (tangent_u * mask).contiguous(),
        (tangent_v * mask).contiguous(),
        (second_uu * mask).contiguous(),
        (second_uv * mask).contiguous(),
        (second_vv * mask).contiguous(),
        stencil_valid.contiguous(),
    )
