"""View-axis sufficient-statistic reductions."""

from __future__ import annotations

import torch
import torch.distributed as dist

from ..profiling.nvtx import profile_range
from .process_mesh import ProcessMesh


@profile_range("P4 view reduction")
def reduce_view_statistics(
    statistic: torch.Tensor, mesh: ProcessMesh, *, asynchronous: bool = False
):
    if not statistic.is_cuda or not statistic.is_contiguous():
        raise ValueError("view statistic must be contiguous CUDA storage")
    if not dist.is_initialized() or mesh.view_size == 1:
        return None
    return dist.all_reduce(
        statistic,
        op=dist.ReduceOp.SUM,
        group=mesh.view_group,
        async_op=asynchronous,
    )
