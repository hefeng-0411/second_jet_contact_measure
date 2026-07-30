"""Tensor-index construction and spatial coverage checks."""

from __future__ import annotations

from .schema import TensorRecord


def records_cover_lattice(
    records: list[TensorRecord] | tuple[TensorRecord],
    lattice_shape: list[int] | tuple[int],
) -> bool:
    if len(lattice_shape) != 3:
        raise ValueError("lattice shape must contain x, y, z")
    nx, ny, nz = lattice_shape
    owner = bytearray(nx * ny * nz)
    for record in records:
        (x0, x1), (y0, y1), (z0, z1) = record.global_lattice_bounds
        if not (0 <= x0 < x1 <= nx and 0 <= y0 < y1 <= ny and 0 <= z0 < z1 <= nz):
            return False
        for z in range(z0, z1):
            for y in range(y0, y1):
                base = (z * ny + y) * nx
                for x in range(x0, x1):
                    index = base + x
                    if owner[index]:
                        return False
                    owner[index] = 1
    return all(owner)


def intersecting_records(
    records: list[TensorRecord] | tuple[TensorRecord],
    bounds: list[list[int]] | tuple[tuple[int, int]],
) -> list[TensorRecord]:
    result = []
    for record in records:
        intersects = all(
            max(saved[0], requested[0]) < min(saved[1], requested[1])
            for saved, requested in zip(record.global_lattice_bounds, bounds)
        )
        if intersects:
            result.append(record)
    return result
