import torch

from second_jet_contact_measure.optimization.multilevel_preconditioner import (
    TwoLevelPreconditioner,
    restrict_full_weighting,
)


def test_two_level_preconditioner_is_positive_and_symmetric():
    diagonal = torch.full((1, 2, 4, 4, 4), 2.0)
    coarse = torch.full_like(restrict_full_weighting(diagonal), 1.5)
    preconditioner = TwoLevelPreconditioner(diagonal, coarse)
    generator = torch.Generator().manual_seed(612)
    left = torch.randn(diagonal.shape, generator=generator)
    right = torch.randn(diagonal.shape, generator=generator)
    assert preconditioner.symmetry_residual(left, right) < 1.0e-7
    value = preconditioner.apply(left)
    assert float(torch.sum(left * value)) > 0
