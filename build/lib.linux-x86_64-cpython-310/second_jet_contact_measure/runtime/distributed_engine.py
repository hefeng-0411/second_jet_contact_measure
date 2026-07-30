"""Ownership of Protocol 4 topology, buffers, and CUDA streams."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..config.protocol4 import Protocol4Config
from ..distributed.halo_buffers import HaloBufferFamilies
from ..distributed.neighbors import NeighborMap, build_neighbors
from ..distributed.process_mesh import ProcessMesh
from ..distributed.spatial_partition import SpatialPartition, choose_spatial_grid
from ..distributed.streams import DistributedStreams
from ..distributed.view_partition import ViewPartition


@dataclass
class DistributedEngine:
    config: Protocol4Config
    mesh: ProcessMesh
    spatial: SpatialPartition
    views: ViewPartition
    neighbors: NeighborMap
    buffers: HaloBufferFamilies
    streams: DistributedStreams

    @classmethod
    def create(
        cls,
        config: Protocol4Config,
        *,
        batch: int,
        padded_rank: int,
        device: torch.device | str,
    ) -> "DistributedEngine":
        config.validate()
        mesh = ProcessMesh.create(config.spatial_size, config.view_size)
        grid = choose_spatial_grid(config.lattice_shape, config.spatial_size)
        spatial = SpatialPartition(config.lattice_shape, grid, mesh.gx)
        views = ViewPartition(config.conditioning_views, config.view_size, mesh.gv)
        views.validate()
        nz, ny, nx = spatial.local_shape_zyx
        shape = (batch, nz, ny, nx, padded_rank)
        return cls(
            config,
            mesh,
            spatial,
            views,
            build_neighbors(spatial, mesh),
            HaloBufferFamilies.allocate(shape, device=device),
            DistributedStreams.create(torch.device(device)),
        )
