import torch

from second_jet_contact_measure.extraction.vggt_projection import project_vggt


def test_vggt_depth_point_and_normal_consistency():
    depths = torch.tensor([1.0, 2.0, 3.0]).reshape(1, 1, 1, 1, 3)
    weights = torch.tensor([1.0, 2.0, 1.0]).reshape(1, 1, 1, 1, 3)
    center = torch.zeros(1, 1, 3)
    direction = torch.tensor([0.0, 0.0, 1.0]).reshape(1, 1, 1, 1, 3)
    normals = direction[:, :, :, :, None].expand(1, 1, 1, 1, 3, 3)
    result = project_vggt(
        depths,
        weights,
        center,
        direction,
        normals,
        torch.eye(3),
    )
    assert torch.allclose(result.depth, torch.tensor([[[[2.0]]]]))
    expected_points = (
        center[:, :, None, None]
        + result.depth.unsqueeze(-1) * direction
    )
    assert torch.allclose(result.points, expected_points)
    assert torch.allclose(torch.linalg.vector_norm(result.normals, dim=-1), torch.ones(1, 1, 1, 1))
