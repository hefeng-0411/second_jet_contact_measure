"""Deterministic two-dimensional process mesh."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch.distributed as dist


@dataclass
class ProcessMesh:
    world_size: int
    spatial_size: int
    view_size: int
    rank: int
    spatial_groups: tuple[object, ...] = field(default_factory=tuple)
    view_groups: tuple[object, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if self.world_size not in (1, 2, 3, 4):
            raise ValueError("supported world sizes are 1, 2, 3, and 4")
        if self.spatial_size * self.view_size != self.world_size:
            raise ValueError("spatial_size * view_size must equal world_size")
        if not 0 <= self.rank < self.world_size:
            raise ValueError("rank is outside the process mesh")

    @property
    def gx(self) -> int:
        return self.rank // self.view_size

    @property
    def gv(self) -> int:
        return self.rank % self.view_size

    def linear_rank(self, gx: int, gv: int) -> int:
        if not (0 <= gx < self.spatial_size and 0 <= gv < self.view_size):
            raise ValueError("mesh coordinate is out of range")
        return gx * self.view_size + gv

    def spatial_ranks(self, gv: int) -> tuple[int, ...]:
        return tuple(self.linear_rank(gx, gv) for gx in range(self.spatial_size))

    def view_ranks(self, gx: int) -> tuple[int, ...]:
        return tuple(self.linear_rank(gx, gv) for gv in range(self.view_size))

    @property
    def spatial_group(self):
        return self.spatial_groups[self.gv] if self.spatial_groups else None

    @property
    def view_group(self):
        return self.view_groups[self.gx] if self.view_groups else None

    @classmethod
    def create(
        cls,
        spatial_size: int,
        view_size: int,
        *,
        rank: int | None = None,
        world_size: int | None = None,
    ) -> "ProcessMesh":
        initialized = dist.is_available() and dist.is_initialized()
        actual_world = dist.get_world_size() if initialized else 1
        actual_rank = dist.get_rank() if initialized else 0
        world = actual_world if world_size is None else world_size
        local_rank = actual_rank if rank is None else rank
        mesh = cls(world, spatial_size, view_size, local_rank)
        if initialized:
            if actual_world != world or actual_rank != local_rank:
                raise ValueError("configured rank/world do not match torch.distributed")
            # Every rank executes these loops in exactly the same global order.
            spatial = tuple(
                dist.new_group(ranks=list(mesh.spatial_ranks(gv)), backend="nccl")
                for gv in range(view_size)
            )
            views = tuple(
                dist.new_group(ranks=list(mesh.view_ranks(gx)), backend="nccl")
                for gx in range(spatial_size)
            )
            mesh.spatial_groups = spatial
            mesh.view_groups = views
        return mesh

    def barrier(self) -> None:
        if dist.is_initialized():
            dist.barrier()
