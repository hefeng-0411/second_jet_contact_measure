"""Deterministic three-dimensional ownership decomposition."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product


def choose_spatial_grid(
    lattice_shape: tuple[int, int, int], spatial_size: int
) -> tuple[int, int, int]:
    """Minimize the specified face-traffic proxy, breaking ties lexically."""
    n1, n2, n3 = lattice_shape
    candidates: list[tuple[float, tuple[int, int, int]]] = []
    for g1 in range(1, spatial_size + 1):
        for g2 in range(1, spatial_size + 1):
            if spatial_size % (g1 * g2):
                continue
            g3 = spatial_size // (g1 * g2)
            score = n2 * n3 / (g2 * g3) + n1 * n3 / (g1 * g3) + n1 * n2 / (g1 * g2)
            candidates.append((score, (g1, g2, g3)))
    if not candidates:
        raise ValueError("spatial_size has no integer factorization")
    return min(candidates, key=lambda item: (item[0], item[1]))[1]


def _bounds(length: int, parts: int, coordinate: int) -> tuple[int, int]:
    start = coordinate * length // parts
    stop = (coordinate + 1) * length // parts
    return start, stop


@dataclass(frozen=True)
class SpatialPartition:
    lattice_shape: tuple[int, int, int]  # X, Y, Z
    process_grid: tuple[int, int, int]
    spatial_rank: int

    def __post_init__(self) -> None:
        if self.process_grid[0] * self.process_grid[1] * self.process_grid[2] <= self.spatial_rank:
            raise ValueError("spatial rank is out of range")
        if any(g <= 0 for g in self.process_grid):
            raise ValueError("process-grid dimensions must be positive")

    @property
    def coordinate(self) -> tuple[int, int, int]:
        g1, g2, g3 = self.process_grid
        p1 = self.spatial_rank % g1
        q = self.spatial_rank // g1
        p2 = q % g2
        p3 = q // g2
        return p1, p2, p3

    def rank_at(self, coordinate: tuple[int, int, int]) -> int:
        p1, p2, p3 = coordinate
        g1, g2, g3 = self.process_grid
        if not (0 <= p1 < g1 and 0 <= p2 < g2 and 0 <= p3 < g3):
            raise ValueError("coordinate is outside process grid")
        return p1 + g1 * (p2 + g2 * p3)

    @property
    def bounds_xyz(self) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
        return tuple(
            _bounds(n, g, p)
            for n, g, p in zip(self.lattice_shape, self.process_grid, self.coordinate)
        )  # type: ignore[return-value]

    @property
    def local_shape_zyx(self) -> tuple[int, int, int]:
        bx, by, bz = self.bounds_xyz
        return bz[1] - bz[0], by[1] - by[0], bx[1] - bx[0]

    def owner(self, indices_xyz: tuple[int, int, int]) -> int:
        coords = []
        for index, length, parts in zip(indices_xyz, self.lattice_shape, self.process_grid):
            if not 0 <= index < length:
                raise ValueError("lattice index is out of range")
            coords.append(min(parts - 1, ((index + 1) * parts - 1) // length))
        return self.rank_at(tuple(coords))

    @classmethod
    def all(
        cls, lattice_shape: tuple[int, int, int], spatial_size: int
    ) -> tuple["SpatialPartition", ...]:
        grid = choose_spatial_grid(lattice_shape, spatial_size)
        return tuple(cls(lattice_shape, grid, rank) for rank in range(spatial_size))

    @staticmethod
    def assert_exact_coverage(partitions: tuple["SpatialPartition", ...]) -> None:
        if not partitions:
            raise ValueError("at least one partition is required")
        shape = partitions[0].lattice_shape
        covered = set()
        for part in partitions:
            if part.lattice_shape != shape:
                raise ValueError("partition lattice shapes differ")
            (x0, x1), (y0, y1), (z0, z1) = part.bounds_xyz
            for index in product(range(x0, x1), range(y0, y1), range(z0, z1)):
                if index in covered:
                    raise ValueError("spatial ownership overlaps")
                covered.add(index)
        if len(covered) != shape[0] * shape[1] * shape[2]:
            raise ValueError("spatial ownership has gaps")
