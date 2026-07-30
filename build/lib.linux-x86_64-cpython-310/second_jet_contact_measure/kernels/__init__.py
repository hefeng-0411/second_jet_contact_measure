"""Validated CUDA acceleration with autograd-safe PyTorch routing."""

from __future__ import annotations

import torch

from ..errors import CudaBuildError
from ..geometry.image_jets import second_image_jet_reference
from ..geometry.rays import metric_normalized_rays

try:
    from . import _C
except ImportError:
    _C = None


def image_jets(images: torch.Tensor) -> torch.Tensor:
    """Return ``[N,18,H,W]`` jets, using CUDA only for inference tensors."""
    if images.requires_grad or images.device.type != "cuda":
        return second_image_jet_reference(images)
    if _C is None:
        raise CudaBuildError(
            "field=image_jets CUDA extension; observed=not importable; "
            "required invariant=compiled _C module"
        )
    output = _C.image_jets(images)
    return output.permute(0, 3, 1, 2).contiguous()


def ray_lift(
    q: torch.Tensor,
    metric: torch.Tensor,
    batch_indices: torch.Tensor,
    epsilon: float,
) -> torch.Tensor:
    """Normalize pre-lifted CUDA FP32 ``q[R,3]`` with per-object metrics."""
    if q.requires_grad:
        selected_metric = metric.index_select(0, batch_indices.to(torch.int64))
        norm = torch.sqrt(
            torch.einsum("ri,rij,rj->r", q, selected_metric, q) + epsilon
        )
        return (q / norm[:, None]).contiguous()
    if q.device.type != "cuda":
        selected_metric = metric.index_select(0, batch_indices.to(torch.int64))
        norm = torch.sqrt(
            torch.einsum("ri,rij,rj->r", q, selected_metric, q) + epsilon
        )
        return (q / norm[:, None]).contiguous()
    if _C is None:
        raise CudaBuildError(
            "field=ray_lift CUDA extension; observed=not importable; "
            "required invariant=compiled _C module"
        )
    return _C.ray_lift(q, metric, batch_indices, epsilon)


__all__ = ["image_jets", "ray_lift"]
