"""Protocol 5 view over the immutable Protocol 4 process mesh."""

from __future__ import annotations

from dataclasses import dataclass
import os

import torch
import torch.distributed as dist

from ..runtime.distributed_engine import DistributedEngine


@dataclass(frozen=True)
class ExecutionContext:
    engine: DistributedEngine
    world_rank: int
    world_size: int
    local_rank: int
    local_world_size: int
    g_x: int
    g_v: int
    G_x: int
    G_v: int
    spatial_group: object | None
    view_group: object | None
    spatial_representative_group: object | None
    global_rank_zero: bool
    device: torch.device
    compute_stream: torch.cuda.Stream | None
    halo_stream: torch.cuda.Stream | None
    routing_stream: torch.cuda.Stream | None

    @classmethod
    def from_engine(cls, engine: DistributedEngine) -> "ExecutionContext":
        mesh = engine.mesh
        local_rank = int(os.environ.get("LOCAL_RANK", mesh.rank))
        local_world = int(os.environ.get("LOCAL_WORLD_SIZE", mesh.world_size))
        representatives = None
        if dist.is_available() and dist.is_initialized():
            ranks = [mesh.linear_rank(gx, 0) for gx in range(mesh.spatial_size)]
            representatives = dist.new_group(ranks=ranks, backend="nccl")
        streams = engine.streams
        return cls(
            engine,
            mesh.rank,
            mesh.world_size,
            local_rank,
            local_world,
            mesh.gx,
            mesh.gv,
            mesh.spatial_size,
            mesh.view_size,
            mesh.spatial_group,
            mesh.view_group,
            representatives,
            mesh.rank == 0,
            torch.device("cuda", local_rank),
            streams.compute,
            streams.halo,
            streams.routing,
        )

    def barrier(self) -> None:
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
