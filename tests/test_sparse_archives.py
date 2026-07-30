import torch
from pathlib import Path

from second_jet_contact_measure.data.sparse_archives import (
    load_feature_archives,
    load_ss_archives,
)


def test_verified_archive_canonicalization(representative):
    features = load_feature_archives([representative.features])
    ss = load_ss_archives([representative.ss_latents])
    assert features.coordinates.dtype == torch.int32
    assert features.values.dtype == torch.bfloat16
    assert features.logical_channels == 1024
    assert features.values.shape[1] % 16 == 0
    assert features.offsets.tolist() == [0, features.values.shape[0]]
    expected_feature_zyx = (
        ((features.positions_normalized + 1.0) * 0.5 * 64.0 - 0.5)
        .round()
        .to(torch.int32)[:, [2, 1, 0]]
    )
    assert torch.equal(features.coordinates[:, 1:], expected_feature_zyx)
    assert ss.coordinates.dtype == torch.int32
    assert ss.logical_channels == 8
    assert ss.values.shape[1] == 16
    assert ss.lattice_shape == (16, 16, 16)
    assert torch.count_nonzero(ss.values[:, 8:]) == 0
    assert float(ss.positions_normalized.abs().max()) < 1.0
    expected_ss_zyx = (
        ((ss.positions_normalized + 1.0) * 0.5 * 16.0 - 0.5)
        .round()
        .to(torch.int32)[:, [2, 1, 0]]
    )
    assert torch.equal(ss.coordinates[:, 1:], expected_ss_zyx)


def test_missing_sparse_archives_are_empty_and_masked(tmp_path: Path):
    features = load_feature_archives([tmp_path / "missing_features.npz"])
    ss = load_ss_archives([tmp_path / "missing_ss.npz"])
    assert features.coordinates.shape == (0, 4)
    assert features.values.shape == (0, 1024)
    assert features.offsets.tolist() == [0, 0]
    assert features.validity_mask.tolist() == [False]
    assert ss.coordinates.shape == (0, 4)
    assert ss.values.shape == (0, 16)
    assert ss.offsets.tolist() == [0, 0]
    assert ss.validity_mask.tolist() == [False]
