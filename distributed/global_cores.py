"""Deterministic synchronization of replicated non-spatial cores."""

from __future__ import annotations

import torch
import torch.distributed as dist

from ..profiling.nvtx import profile_range
from .process_mesh import ProcessMesh


@profile_range("P4 global-core synchronization")
def synchronize_global_core(core: torch.Tensor, mesh: ProcessMesh) -> torch.Tensor:
    """View reduction, spatial-representative reduction, then view broadcast."""
    if not core.is_cuda or not core.is_contiguous():
        raise ValueError("global core must be contiguous CUDA storage")
    if not dist.is_initialized() or mesh.world_size == 1:
        return core
    if mesh.view_size > 1:
        dist.all_reduce(core, group=mesh.view_group)
    if mesh.gv == 0 and mesh.spatial_size > 1:
        dist.all_reduce(core, group=mesh.spatial_group)
    if mesh.view_size > 1:
        source = mesh.linear_rank(mesh.gx, 0)
        dist.broadcast(core, src=source, group=mesh.view_group)
    return core


def synchronize_global_cores(
    cores: tuple[torch.Tensor, ...], mesh: ProcessMesh
) -> tuple[torch.Tensor, ...]:
    for core in cores:
        synchronize_global_core(core, mesh)
    return cores
