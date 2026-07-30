"""Configuration for Protocol 4 distributed execution."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Protocol4Config:
    world_size: int
    spatial_size: int
    view_size: int
    lattice_shape: tuple[int, int, int] = (32, 32, 32)
    conditioning_views: int = 24
    halo_width: int = 2
    backend: str = "nccl"
    batch_size: int = 1
    memory_budget_gib: int = 44
    checkpoint_root: str = "checkpoints"
    kernel_tuning: str = "ampere"

    def validate(self) -> None:
        if self.world_size not in (2, 3, 4):
            raise ValueError("Protocol 4 supports world sizes 2, 3, and 4")
        if self.spatial_size * self.view_size != self.world_size:
            raise ValueError("spatial_size * view_size must equal world_size")
        if self.halo_width != 2:
            raise ValueError("centered cubic B-splines require halo_width=2")
        if len(self.lattice_shape) != 3 or any(n <= 0 for n in self.lattice_shape):
            raise ValueError("lattice_shape must contain three positive dimensions")
        if self.conditioning_views < 0:
            raise ValueError("conditioning_views must be nonnegative")
        if self.backend != "nccl":
            raise ValueError("production Protocol 4 communication requires NCCL")
