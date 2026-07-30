import torch

from second_jet_contact_measure.optimization.extraction_refinement import (
    ExtractionCell,
    condition_gaussian_covariances,
    global_edge_id,
    refine_extraction_cells,
)


def test_extraction_refinement_and_gaussian_conditioning_are_deterministic():
    cell = ExtractionCell((-1, -1, -1), (1, 1, 1), 0, 0)
    result = refine_extraction_cells(
        [cell],
        lambda points: points.square().sum(dim=1, keepdim=True),
        tolerance=0.1,
        max_level=1,
    )
    assert result.refined_parent_count == 1
    assert len(result.cells) == 8
    covariance = torch.diag(torch.tensor([1.0e-10, 1.0, 100.0]))[None]
    conditioned, condition = condition_gaussian_covariances(
        covariance,
        sigma_minimum=0.01,
        sigma_maximum=2.0,
        condition_maximum=100.0,
    )
    assert float(condition.max()) <= 100.0 + 1.0e-5
    assert torch.isfinite(conditioned).all()
    assert global_edge_id("uid", 4, 2, 1) == global_edge_id("uid", 2, 4, 1)
