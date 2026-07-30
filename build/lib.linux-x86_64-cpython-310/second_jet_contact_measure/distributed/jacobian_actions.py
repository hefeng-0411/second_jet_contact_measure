"""Communication-complete wrappers for distributed matrix-free actions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from .global_cores import synchronize_global_cores
from .halo_adjoint import scatter_halo_adjoint
from .halo_buffers import HaloBuffers
from .halo_exchange import gather_halo
from .neighbors import NeighborMap
from .process_mesh import ProcessMesh
from .view_reduction import reduce_view_statistics


@dataclass(frozen=True)
class DistributedVector:
    gx: torch.Tensor
    global_cores: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def apply_distributed_action(
    direction: DistributedVector,
    mesh: ProcessMesh,
    neighbors: NeighborMap,
    buffers: HaloBuffers,
    local_action: Callable[[torch.Tensor, tuple[torch.Tensor, ...]], DistributedVector],
    *,
    sufficient_statistic: torch.Tensor | None = None,
    needs_adjoint_scatter: bool = False,
) -> DistributedVector:
    extended = gather_halo(
        direction.gx,
        buffers,
        neighbors,
        group=mesh.spatial_group,
    )
    result = local_action(extended, direction.global_cores)
    if sufficient_statistic is not None:
        reduce_view_statistics(sufficient_statistic, mesh)
    synchronize_global_cores(result.global_cores, mesh)
    gx = (
        scatter_halo_adjoint(result.gx, buffers, neighbors, group=mesh.spatial_group)
        if needs_adjoint_scatter
        else result.gx
    )
    return DistributedVector(gx, result.global_cores)


def apply_distributed_F_plus(*args, **kwargs) -> DistributedVector:
    return apply_distributed_action(*args, **kwargs)


def apply_distributed_F_plus_adjoint(*args, **kwargs) -> DistributedVector:
    kwargs["needs_adjoint_scatter"] = True
    return apply_distributed_action(*args, **kwargs)
