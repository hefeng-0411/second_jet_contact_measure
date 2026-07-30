import torch

from second_jet_contact_measure.distributed.halo_adjoint import scatter_halo_adjoint
from second_jet_contact_measure.distributed.halo_buffers import HaloBuffers
from second_jet_contact_measure.distributed.halo_exchange import gather_halo
from second_jet_contact_measure.distributed.neighbors import NeighborMap
from second_jet_contact_measure.distributed.process_mesh import ProcessMesh
from second_jet_contact_measure.distributed.spatial_partition import (
    SpatialPartition,
    choose_spatial_grid,
)
from second_jet_contact_measure.distributed.topology import halo_volume
from second_jet_contact_measure.distributed.view_partition import ViewPartition


def test_process_mesh_rank_mapping_for_all_supported_sizes():
    for world, spatial, views in ((2, 2, 1), (3, 3, 1), (4, 2, 2)):
        for rank in range(world):
            mesh = ProcessMesh(world, spatial, views, rank)
            assert mesh.linear_rank(mesh.gx, mesh.gv) == rank
            assert len(mesh.spatial_ranks(mesh.gv)) == spatial
            assert len(mesh.view_ranks(mesh.gx)) == views


def test_exact_uneven_spatial_coverage_and_owner():
    for size in (2, 3, 4):
        parts = SpatialPartition.all((31, 32, 33), size)
        SpatialPartition.assert_exact_coverage(parts)
        for part in parts:
            bounds = part.bounds_xyz
            index = tuple(lo for lo, _ in bounds)
            assert part.owner(index) == part.spatial_rank


def test_factorization_is_deterministic_and_surface_minimal():
    assert choose_spatial_grid((32, 32, 32), 4) == (1, 2, 2)
    assert choose_spatial_grid((31, 32, 33), 3) == (1, 1, 3)


def test_view_partition_supports_uneven_and_empty_shards():
    partitions = [ViewPartition(2, 4, rank) for rank in range(4)]
    assert [part.count for part in partitions] == [0, 1, 0, 1]
    assert [index for part in partitions for index in part.indices] == [0, 1]


def test_halo_volume_formula():
    assert halo_volume((4, 5, 6), 2) == 4 * (6 * 5 + 6 * 4 + 5 * 4) + 16 * (6 + 5 + 4) + 64


def test_single_rank_halo_primal_and_adjoint_identity():
    device = torch.device("cuda")
    local = torch.randn((1, 4, 5, 6, 16), device=device).contiguous()
    buffers = HaloBuffers.allocate(local.shape, device=device, dtype=torch.float32)
    neighbors = NeighborMap(None, None, None, None, None, None)
    extended = gather_halo(local, buffers, neighbors)
    assert torch.equal(extended[:, 2:-2, 2:-2, 2:-2], local)
    cotangent = torch.randn_like(extended)
    adjoint = scatter_halo_adjoint(cotangent, buffers, neighbors)
    primal_inner = torch.sum(extended.double() * cotangent.double())
    adjoint_inner = torch.sum(local.double() * adjoint.double())
    relative_residual = torch.abs(primal_inner - adjoint_inner) / (
        1 + torch.abs(primal_inner) + torch.abs(adjoint_inner)
    )
    assert float(relative_residual) < 1.0e-6
