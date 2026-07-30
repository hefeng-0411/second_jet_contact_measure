"""Per-ray normalized contact reliability and exact Jacobian actions."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..errors import TensorLayoutError


@dataclass(frozen=True)
class ContactReliability:
    """Raw and per-ray normalized nonnegative contact masses."""

    raw: torch.Tensor
    normalized: torch.Tensor
    denominator: torch.Tensor
    validity_mask: torch.Tensor


def contact_reliability(
    conditioning_mask: torch.Tensor,
    foreground_mask: torch.Tensor,
    confidence: torch.Tensor,
    anchor_density: torch.Tensor,
    quadrature_weights: torch.Tensor,
    *,
    epsilon: float = 1.0e-8,
) -> ContactReliability:
    """Evaluate and normalize ``Mcond Mfg c pi w`` for ``[R,Q]`` contacts."""
    shape = quadrature_weights.shape
    tensors = (conditioning_mask, foreground_mask, confidence, anchor_density)
    if quadrature_weights.ndim != 2 or any(tensor.shape != shape for tensor in tensors):
        raise TensorLayoutError(
            f"tensor=reliability factors; observed shape={shape} and "
            f"{[tuple(t.shape) for t in tensors]}; required equal [R,Q]"
        )
    if epsilon <= 0:
        raise ValueError("reliability epsilon must be positive")
    conditioning = conditioning_mask.to(dtype=torch.bool)
    foreground = foreground_mask.to(dtype=torch.bool)
    finite = all(
        torch.isfinite(tensor).all()
        for tensor in (confidence, anchor_density, quadrature_weights)
    )
    if not finite:
        raise TensorLayoutError("reliability scalar factors must be finite")
    valid = conditioning & foreground
    raw = (
        valid.float()
        * confidence.float().clamp_min(0.0)
        * anchor_density.float().clamp_min(0.0)
        * quadrature_weights.float().clamp_min(0.0)
    )
    denominator = epsilon + raw.sum(dim=1, keepdim=True)
    normalized = raw / denominator
    return ContactReliability(
        raw.contiguous(),
        normalized.contiguous(),
        denominator.contiguous(),
        (valid & (raw > 0)).contiguous(),
    )


def reliability_jvp(
    raw: torch.Tensor,
    tangent: torch.Tensor,
    *,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    """Apply ``δ(a/Z)=δa/Z-a sum(δa)/Z²`` per ray."""
    if raw.shape != tangent.shape or raw.ndim != 2:
        raise TensorLayoutError("reliability JVP requires equal [R,Q] tensors")
    denominator = epsilon + raw.sum(dim=1, keepdim=True)
    tangent_sum = tangent.sum(dim=1, keepdim=True)
    return (
        tangent / denominator - raw * tangent_sum / denominator.square()
    ).contiguous()


def reliability_vjp(
    raw: torch.Tensor,
    cotangent: torch.Tensor,
    *,
    epsilon: float = 1.0e-8,
) -> torch.Tensor:
    """Apply the transpose per-ray reliability Jacobian."""
    if raw.shape != cotangent.shape or raw.ndim != 2:
        raise TensorLayoutError("reliability VJP requires equal [R,Q] tensors")
    denominator = epsilon + raw.sum(dim=1, keepdim=True)
    correction = (cotangent * raw).sum(dim=1, keepdim=True)
    return (
        cotangent / denominator - correction / denominator.square()
    ).contiguous()
