"""Face-neighbor mapping for a three-dimensional process grid."""

from __future__ import annotations

from dataclasses import dataclass

from .process_mesh import ProcessMesh
from .spatial_partition import SpatialPartition


@dataclass(frozen=True)
class NeighborMap:
    x_minus: int | None
    x_plus: int | None
    y_minus: int | None
    y_plus: int | None
    z_minus: int | None
    z_plus: int | None

    def for_axis(self, axis: str) -> tuple[int | None, int | None]:
        return getattr(self, f"{axis}_minus"), getattr(self, f"{axis}_plus")


def build_neighbors(partition: SpatialPartition, mesh: ProcessMesh) -> NeighborMap:
    coordinate = list(partition.coordinate)
    dimensions = partition.process_grid
    values: list[int | None] = []
    for axis in range(3):
        for delta in (-1, 1):
            peer_coordinate = coordinate.copy()
            peer_coordinate[axis] += delta
            if not 0 <= peer_coordinate[axis] < dimensions[axis]:
                values.append(None)
            else:
                peer_gx = partition.rank_at(tuple(peer_coordinate))
                values.append(mesh.linear_rank(peer_gx, mesh.gv))
    return NeighborMap(*values)
