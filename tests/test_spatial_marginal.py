import torch

from second_jet_contact_measure.extraction.spatial_marginal import integrate_spatial_marginal


def test_joint_spatial_marginal_quadrature():
    spatial = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    normals = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    curvature = torch.stack((torch.eye(3), 2 * torch.eye(3)))
    appearance = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    weights = torch.ones(2)

    def density(x, n, b, a):
        return torch.ones(x.shape[0], n.shape[0], b.shape[0], a.shape[0])

    result = integrate_spatial_marginal(
        spatial,
        normals,
        weights,
        curvature,
        weights,
        appearance,
        weights,
        density,
        spatial_tile=1,
        normal_block=1,
        curvature_block=1,
        appearance_block=1,
    )
    assert torch.equal(result.mass, torch.tensor([8.0, 8.0]))
    assert torch.equal(result.normal, torch.zeros(2, 3))
    assert torch.allclose(result.appearance, torch.tensor([[4.0, 4.0, 0.0]]).expand(2, 3))
