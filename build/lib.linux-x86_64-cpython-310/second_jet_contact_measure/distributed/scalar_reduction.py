"""Global scalar algebra with a single replicated-state ownership convention."""

from __future__ import annotations

import torch
import torch.distributed as dist

from .process_mesh import ProcessMesh


def global_sum(value: torch.Tensor, mesh: ProcessMesh) -> torch.Tensor:
    result = value.clone()
    if dist.is_initialized() and mesh.world_size > 1:
        dist.all_reduce(result, op=dist.ReduceOp.SUM)
    return result


def distributed_inner(
    spatial_left: torch.Tensor,
    spatial_right: torch.Tensor,
    global_left: tuple[torch.Tensor, ...],
    global_right: tuple[torch.Tensor, ...],
    mesh: ProcessMesh,
    *,
    validation_fp64: bool = False,
) -> torch.Tensor:
    dtype = torch.float64 if validation_fp64 else torch.float32
    local = torch.zeros((), device=spatial_left.device, dtype=dtype)
    # Gx is replicated over views: gv=0 owns its contribution.
    if mesh.gv == 0:
        local.add_(torch.sum(spatial_left.to(dtype) * spatial_right.to(dtype)))
    # Global cores are replicated over the full mesh: rank zero owns them.
    if mesh.rank == 0:
        for left, right in zip(global_left, global_right):
            local.add_(torch.sum(left.to(dtype) * right.to(dtype)))
    return global_sum(local, mesh)


def distributed_norm(
    spatial: torch.Tensor,
    globals_: tuple[torch.Tensor, ...],
    mesh: ProcessMesh,
) -> torch.Tensor:
    return torch.sqrt(torch.clamp(distributed_inner(spatial, spatial, globals_, globals_, mesh), min=0))
