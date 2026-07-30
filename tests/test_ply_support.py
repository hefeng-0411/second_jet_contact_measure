import numpy as np
import torch

from second_jet_contact_measure.data.ply_support import read_ply_positions
from second_jet_contact_measure.data.sparse_archives import load_feature_archives


def test_binary_ply_positions_match_feature_rows(representative):
    points = read_ply_positions(representative.voxels)
    assert points.dtype == torch.float32
    assert points.ndim == 2 and points.shape[1] == 3
    assert torch.isfinite(points).all()
    assert float(points.min()) >= -0.5
    assert float(points.max()) <= 0.5
    generated = ((points + 0.5) * 64).to(torch.int32)
    archive = load_feature_archives([representative.features])
    order = torch.from_numpy(
        np.lexsort(
            (
                generated[:, 0].numpy(),
                generated[:, 1].numpy(),
                generated[:, 2].numpy(),
            )
        ).astype("int64")
    )
    expected_zyx = generated.index_select(0, order)[:, [2, 1, 0]]
    assert torch.equal(archive.coordinates[:, 1:], expected_zyx)
