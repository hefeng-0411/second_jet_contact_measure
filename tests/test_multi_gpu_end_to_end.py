from second_jet_contact_measure.distributed.process_mesh import ProcessMesh
from second_jet_contact_measure.distributed.spatial_partition import SpatialPartition, choose_spatial_grid


def test_supported_process_meshes_have_exact_spatial_coverage():
    for world_size in (2, 3, 4):
        spatial_size = world_size
        grid = choose_spatial_grid((8, 8, 8), spatial_size)
        partitions = [
            SpatialPartition((8, 8, 8), grid, coordinate)
            for coordinate in range(spatial_size)
        ]
        SpatialPartition.assert_exact_coverage(partitions)
        for rank in range(world_size):
            mesh = ProcessMesh(world_size, spatial_size, 1, rank)
            assert mesh.linear_rank(mesh.gx, mesh.gv) == rank
