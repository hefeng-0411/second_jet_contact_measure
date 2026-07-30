import torch

from second_jet_contact_measure.geometry.contact_quadrature import (
    build_contact_quadrature,
    gauss_legendre,
)


def test_deterministic_contact_shapes_and_weights():
    centers = torch.tensor([[0.0, 0.0, -2.0], [0.1, 0.0, -2.0]])
    directions = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    depth = torch.tensor([2.0, 2.1])
    confidence = torch.tensor([0.9, 0.1])
    anchors = torch.tensor(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.1], [-0.1, 0.0, -0.1]]
    )
    anchor_weights = torch.tensor([1.0, 0.7, 0.5])
    metric = torch.eye(3)
    arguments = dict(
        order=6,
        sigma_min=0.01,
        sigma_max=0.2,
        confidence_lambda=4.0,
        reliable_threshold=0.5,
        support=0.5,
        depth_interval=(1.0, 3.0),
        epsilon=1.0e-8,
    )
    first = build_contact_quadrature(
        centers, directions, depth, confidence, anchors, anchor_weights, metric, **arguments
    )
    second = build_contact_quadrature(
        centers, directions, depth, confidence, anchors, anchor_weights, metric, **arguments
    )
    assert first.depths.shape == (2, 6)
    assert first.positions_x.shape == (12,)
    assert torch.equal(first.depths, second.depths)
    assert torch.allclose(first.weights.reshape(2, 6).sum(1), torch.ones(2))
    nodes, weights = gauss_legendre(6)
    assert torch.allclose(nodes, -nodes.flip(0), atol=1.0e-7)
    assert torch.allclose(weights.sum(), torch.tensor(2.0), atol=1.0e-6)
