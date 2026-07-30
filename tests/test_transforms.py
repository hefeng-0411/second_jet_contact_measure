import torch
from pathlib import Path

from second_jet_contact_measure.data.transforms import (
    parse_transform_bank,
    parse_transform_bank_tolerant,
)


def test_transform_schema_and_artifact_equation(representative):
    bank = parse_transform_bank(representative.transforms, (512, 512))
    assert bank.camera_to_world_opengl.shape == (150, 4, 4)
    assert bank.intrinsics.shape == (150, 3, 3)
    expected = torch.diag(bank.scale)
    assert torch.equal(bank.artifact_affine[:3, :3], expected)
    assert torch.equal(bank.artifact_affine[:3, 3], bank.offset)
    assert torch.allclose(
        bank.camera_to_world_cv[:, :3, 1:3],
        -bank.camera_to_world_opengl[:, :3, 1:3],
    )


def test_missing_camera_json_is_identity_and_masked(tmp_path: Path):
    bank = parse_transform_bank_tolerant(
        tmp_path / "missing.json", (1024, 1024), 24
    )
    expected = torch.eye(4).expand(24, 4, 4)
    assert torch.equal(bank.camera_to_world_cv, expected)
    assert torch.equal(bank.camera_to_world_opengl, expected)
    assert not bank.camera_validity_mask.any()
    assert bank.artifact_affine_valid is False
