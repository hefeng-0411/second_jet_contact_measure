import torch

from second_jet_contact_measure.extraction.conditional_moments import conditional_moments
from second_jet_contact_measure.extraction.spatial_marginal import MarginalMoments


def test_metric_normal_unit_and_curvature_tangency():
    moments = MarginalMoments(
        torch.tensor([2.0]),
        torch.tensor([[0.0, 0.0, 2.0]]),
        torch.tensor([[[2.0, 0.0, 1.0], [0.0, 4.0, 1.0], [1.0, 1.0, 3.0]]]),
        torch.tensor([[1.0, 0.5, 0.25]]),
    )
    metric = torch.diag(torch.tensor([2.0, 3.0, 4.0]))
    result = conditional_moments(moments, metric)
    unit = result.normal[0] @ metric @ result.normal[0]
    assert torch.allclose(unit, torch.tensor(1.0), atol=1.0e-6)
    assert torch.linalg.vector_norm(result.curvature[0] @ result.normal[0]) < 1.0e-6
