import torch

from second_jet_contact_measure.extraction.coordinate_retrofit import (
    normalized_to_raw_covariances,
    normalized_to_raw_normals,
    normalized_to_raw_points,
)


def test_coordinate_point_covariance_and_normal_retrofit():
    affine = torch.diag(torch.tensor([2.0, 3.0, 4.0]))
    offset = torch.tensor([0.2, -0.3, 0.4])
    raw = torch.tensor([[0.5, -0.25, 0.75]])
    normalized = raw @ affine.T + offset
    assert torch.allclose(normalized_to_raw_points(normalized, affine, offset), raw)
    covariance = torch.eye(3)[None]
    result = normalized_to_raw_covariances(covariance, affine)
    expected = torch.diag(torch.tensor([0.25, 1 / 9, 1 / 16]))[None]
    assert torch.allclose(result, expected)
    normals = normalized_to_raw_normals(torch.tensor([[0.0, 0.0, 1.0]]), affine)
    assert torch.allclose(normals, torch.tensor([[0.0, 0.0, 1.0]]))
