import torch

from second_jet_contact_measure.extraction.mesh_projection import marching_tetrahedra


def test_mesh_indices_and_deterministic_ordering():
    z, y, x = torch.meshgrid(
        torch.linspace(-1, 1, 4),
        torch.linspace(-1, 1, 4),
        torch.linspace(-1, 1, 4),
        indexing="ij",
    )
    coordinates = torch.stack((x, y, z), dim=-1)
    mass = x.square() + y.square() + z.square()
    normals = coordinates / torch.clamp(
        torch.linalg.vector_norm(coordinates, dim=-1, keepdim=True),
        min=1.0e-6,
    )
    colors = (coordinates + 1) / 2
    first = marching_tetrahedra(
        mass,
        coordinates,
        normals,
        colors,
        torch.eye(3),
        isovalue=0.8,
        minimum_area=1.0e-12,
    )
    second = marching_tetrahedra(
        mass,
        coordinates,
        normals,
        colors,
        torch.eye(3),
        isovalue=0.8,
        minimum_area=1.0e-12,
    )
    assert torch.equal(first.vertices, second.vertices)
    assert torch.equal(first.faces, second.faces)
    assert first.faces.dtype == torch.int32
    assert first.colors.dtype == torch.uint8
    assert int(first.faces.max()) < first.vertices.shape[0]
