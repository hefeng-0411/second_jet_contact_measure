"""View-microbatched Protocol 4 spatial composition."""

from __future__ import annotations

from typing import Callable

import torch
import torch.distributed as dist


def distributed_render(
    state: object,
    camera_indices: torch.Tensor,
    projector: Callable[[object, torch.Tensor], torch.Tensor],
    *,
    view_microbatch: int,
    spatial_group: object | None,
    g_x: int,
) -> torch.Tensor | None:
    if view_microbatch <= 0:
        raise ValueError("view microbatch must be positive")
    rendered: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, camera_indices.numel(), view_microbatch):
            indices = camera_indices[start : start + view_microbatch]
            image = projector(state, indices).float().contiguous()
            if image.ndim != 4 or image.shape[1] != 3:
                raise ValueError("projector output must have shape [V,3,H,W]")
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(image, op=dist.ReduceOp.SUM, group=spatial_group)
            if g_x == 0:
                rendered.append(image.clamp(0, 1))
    if g_x != 0:
        return None
    return torch.cat(rendered, dim=0) if rendered else torch.empty(0)
