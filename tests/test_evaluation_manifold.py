import pytest
import torch

from second_jet_contact_measure.evaluation.camera_manifold import (
    EvaluationManifold,
    validate_independent_manifold,
)


def test_independent_camera_manifold_and_overlap_rejection():
    conditioning = torch.eye(4).expand(2, 4, 4).clone()
    evaluation = torch.eye(4).expand(1, 4, 4).clone()
    evaluation[:, 0, 3] = 2
    manifold = EvaluationManifold(
        "eval_70",
        torch.tensor([70]),
        evaluation,
        torch.eye(3).expand(1, 3, 3).clone(),
        torch.tensor([True]),
    )
    assert validate_independent_manifold(conditioning, manifold) == 0
    overlap = EvaluationManifold(
        "eval_90",
        torch.tensor([90]),
        conditioning[:1],
        torch.eye(3).expand(1, 3, 3).clone(),
        torch.tensor([True]),
    )
    with pytest.raises(ValueError):
        validate_independent_manifold(conditioning, overlap)
