import json

import torch

from second_jet_contact_measure.checkpoint.reader import CheckpointReader
from second_jet_contact_measure.tests.protocol5_helpers import (
    committed_checkpoint,
    contract_hashes,
)


def test_atomic_checkpoint_roundtrip(tmp_path):
    path = committed_checkpoint(tmp_path)
    reader = CheckpointReader(
        path,
        expected_contract_hashes=contract_hashes(),
        expected_dataset_schema_hash="a" * 64,
    )
    restored = reader.spatial_tensor("gx", ((0, 4), (0, 4), (0, 4)))
    expected = torch.arange(128, dtype=torch.float32).reshape(1, 4, 4, 4, 2)
    assert torch.equal(restored, expected)
    assert json.loads((path / "manifest.json").read_text())["status"] == "COMMITTED"
    assert not (tmp_path / "step_000000000001.tmp").exists()


def test_committed_checkpoint_cannot_be_overwritten(tmp_path):
    committed_checkpoint(tmp_path)
    import pytest

    with pytest.raises(FileExistsError):
        committed_checkpoint(tmp_path)
