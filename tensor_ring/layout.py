"""Logical dimensions, padded ranks, physical layouts, strides, and masks."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def pad_rank(rank: int) -> int:
    if rank <= 0:
        raise ValueError("rank must be positive")
    return 16 * ((rank + 15) // 16)


@dataclass(frozen=True)
class TensorRingLayout:
    """All logical and physical dimensions of the four Protocol 2 cores."""

    batch_size: int
    lattice_shape: tuple[int, int, int]
    normal_dimension: int
    curvature_dimension: int
    appearance_dimension: int
    ranks: tuple[int, int, int]

    def validate(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if len(self.lattice_shape) != 3 or any(size <= 0 for size in self.lattice_shape):
            raise ValueError("lattice_shape must contain three positive sizes")
        if (
            self.normal_dimension <= 0
            or self.curvature_dimension <= 0
            or self.appearance_dimension <= 0
        ):
            raise ValueError("factor basis dimensions must be positive")
        if len(self.ranks) != 3 or any(rank <= 0 for rank in self.ranks):
            raise ValueError("ranks must contain three positive values")

    @property
    def spatial_dimension(self) -> int:
        return self.lattice_shape[0] * self.lattice_shape[1] * self.lattice_shape[2]

    @property
    def padded_ranks(self) -> tuple[int, int, int]:
        return tuple(pad_rank(rank) for rank in self.ranks)

    @property
    def gx_shape(self) -> tuple[int, ...]:
        nx, ny, nz = self.lattice_shape
        return (self.batch_size, nz, ny, nx, self.padded_ranks[0])

    @property
    def gn_shape(self) -> tuple[int, ...]:
        r1, r2, _ = self.padded_ranks
        return (self.batch_size, self.normal_dimension, r1, r2)

    @property
    def gb_shape(self) -> tuple[int, ...]:
        _, r2, r3 = self.padded_ranks
        return (self.batch_size, self.curvature_dimension, r2, r3)

    @property
    def ga_shape(self) -> tuple[int, ...]:
        r3 = self.padded_ranks[2]
        return (self.batch_size, self.appearance_dimension, r3)

    @property
    def core_shapes(self) -> dict[str, tuple[int, ...]]:
        return {
            "Gx": self.gx_shape,
            "Gn": self.gn_shape,
            "GB": self.gb_shape,
            "Ga": self.ga_shape,
        }

    @property
    def core_strides(self) -> dict[str, tuple[int, ...]]:
        return {
            name: tuple(torch.empty(shape).stride())
            for name, shape in self.core_shapes.items()
        }

    def padded_masks(self, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        r1, r2, r3 = self.ranks
        p1, p2, p3 = self.padded_ranks
        gx = (torch.arange(p1, device=device) < r1).view(1, 1, 1, 1, p1)
        gn = (
            (torch.arange(p1, device=device) < r1)[:, None]
            & (torch.arange(p2, device=device) < r2)[None, :]
        ).view(1, 1, p1, p2)
        gb = (
            (torch.arange(p2, device=device) < r2)[:, None]
            & (torch.arange(p3, device=device) < r3)[None, :]
        ).view(1, 1, p2, p3)
        ga = (torch.arange(p3, device=device) < r3).view(1, 1, p3)
        return {
            "Gx": gx.expand(self.gx_shape).contiguous(),
            "Gn": gn.expand(self.gn_shape).contiguous(),
            "GB": gb.expand(self.gb_shape).contiguous(),
            "Ga": ga.expand(self.ga_shape).contiguous(),
        }
