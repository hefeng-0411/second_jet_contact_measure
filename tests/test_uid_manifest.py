import json

import torch


def test_uid_order_and_predicate(manifest):
    assert len(manifest.entries) == 1357
    assert manifest.uids == tuple(sorted(manifest.uids, key=str.encode))
    assert len(manifest.excluded) == 8


def test_physical_conditioning_is_not_a_full_subset(representative):
    full = json.loads(representative.transforms.read_text(encoding="utf-8"))
    conditioning = json.loads(
        representative.conditioning_transforms.read_text(encoding="utf-8")
    )
    full_cameras = torch.tensor(
        [frame["transform_matrix"] for frame in full["frames"]]
    )
    conditioning_cameras = torch.tensor(
        [frame["transform_matrix"] for frame in conditioning["frames"]]
    )
    residual = torch.linalg.matrix_norm(
        conditioning_cameras[:, None] - full_cameras[None, :],
        dim=(-2, -1),
    )
    assert len(full_cameras) == 150
    assert len(conditioning_cameras) == 24
    assert int((residual.amin(dim=1) <= 1.0e-7).sum()) == 0
