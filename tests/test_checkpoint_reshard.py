from pathlib import Path

import pytest
import torch

from second_jet_contact_measure.checkpoint.integrity import tensor_sha256
from second_jet_contact_measure.checkpoint.reshard import restore_spatial_tensor
from second_jet_contact_measure.checkpoint.schema import TensorRecord
from second_jet_contact_measure.distributed.spatial_partition import SpatialPartition


def test_two_saved_shards_restore_new_intersection(tmp_path):
    full = torch.arange(1 * 4 * 4 * 6, dtype=torch.float32).reshape(1, 4, 4, 6, 1)
    records = []
    for coordinate, (start, end) in enumerate(((0, 3), (3, 6))):
        tensor = full[:, :, :, start:end].contiguous()
        path = Path(tmp_path) / f"shard_{coordinate}.pt"
        torch.save({"gx": tensor}, path)
        records.append(
            TensorRecord(
                path.name,
                "gx",
                [[start, end], [0, 4], [0, 4]],
                list(tensor.shape),
                list(tensor.shape),
                str(tensor.dtype),
                list(tensor.stride()),
                [0 for _ in tensor.shape],
                coordinate,
                coordinate,
                "contract",
                tensor_sha256(tensor),
            )
        )
    restored = restore_spatial_tensor(
        Path(tmp_path),
        records,
        ((2, 5), (0, 4), (0, 4)),
        device="cpu",
    )
    assert torch.equal(restored, full[:, :, :, 2:5])


@pytest.mark.parametrize("source_count,target_count", ((2, 3), (3, 4), (4, 2)))
def test_required_process_grid_transitions(tmp_path, source_count, target_count):
    lattice_shape = (12, 8, 6)
    nx, ny, nz = lattice_shape
    canonical = torch.arange(
        nx * ny * nz * 2,
        dtype=torch.float32,
    ).reshape(1, nz, ny, nx, 2)
    records = []
    for source in SpatialPartition.all(lattice_shape, source_count):
        (x0, x1), (y0, y1), (z0, z1) = source.bounds_xyz
        shard = canonical[:, z0:z1, y0:y1, x0:x1].contiguous()
        path = Path(tmp_path) / f"source_{source_count}_{source.spatial_rank}.pt"
        torch.save({"gx": shard}, path)
        records.append(
            TensorRecord(
                path.name,
                "gx",
                [[x0, x1], [y0, y1], [z0, z1]],
                list(shard.shape),
                list(shard.shape),
                str(shard.dtype),
                list(shard.stride()),
                [0 for _ in shard.shape],
                source.spatial_rank,
                source.spatial_rank,
                "contract",
                tensor_sha256(shard),
            )
        )
    restored = torch.empty_like(canonical)
    for target in SpatialPartition.all(lattice_shape, target_count):
        shard = restore_spatial_tensor(
            Path(tmp_path),
            records,
            target.bounds_xyz,
            device="cpu",
        )
        (x0, x1), (y0, y1), (z0, z1) = target.bounds_xyz
        restored[:, z0:z1, y0:y1, x0:x1].copy_(shard)
    assert torch.equal(restored, canonical)
