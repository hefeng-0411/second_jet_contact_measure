import torch
from pathlib import Path

from second_jet_contact_measure.data.bounding_box import (
    parse_bounding_box,
    parse_bounding_box_tolerant,
)


def test_box_endpoints_and_metric(representative):
    box = parse_bounding_box(representative.bounding_box)
    assert torch.allclose(box.normalize(box.minimum), -torch.ones(3), atol=1.0e-6)
    assert torch.allclose(box.normalize(box.maximum), torch.ones(3), atol=1.0e-6)
    delta = torch.tensor([0.2, -0.7, 0.4])
    physical = box.denormalize(delta) - box.denormalize(torch.zeros(3))
    assert torch.allclose(physical.square().sum(), delta @ box.metric @ delta, atol=1.0e-7)


def test_missing_box_json_is_identity_and_masked(tmp_path: Path):
    box = parse_bounding_box_tolerant(tmp_path / "missing.json")
    assert box.valid is False
    assert torch.equal(box.box_to_normalized, torch.eye(4))
    assert torch.equal(box.metric, torch.eye(3))
