import torch

from second_jet_contact_measure.extraction.gaussian_projection import project_gaussians


def test_gaussian_covariance_symmetry_positivity_and_opacity():
    result = project_gaussians(
        torch.tensor([[0.0, 0.0, 0.0]]),
        torch.tensor([[0.0, 0.0, 1.0]]),
        torch.tensor([[[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 0.0]]]),
        torch.tensor([[1.2, -0.2, 0.5]]),
        torch.tensor([0.7]),
        torch.eye(3),
        torch.eye(3),
        torch.zeros(3),
        cell_scale=0.1,
        tangent_scale=0.75,
        curvature_scale=1.0,
        normal_scale=0.2,
        minimum_scale=1.0e-4,
        maximum_scale=0.25,
    )
    assert torch.allclose(result.covariance_normalized, result.covariance_normalized.transpose(-1, -2))
    assert torch.linalg.eigvalsh(result.covariance_normalized).min() > 0
    assert 0 <= result.opacity.item() <= 1
    assert torch.equal(result.colors, torch.tensor([[1.0, 0.0, 0.5]]))
