"""Validate production slice-only checkpoint restore across 2/3/4 owners."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from second_jet_contact_measure.checkpoint.integrity import tensor_sha256
from second_jet_contact_measure.checkpoint.reshard import restore_spatial_tensor
from second_jet_contact_measure.checkpoint.schema import TensorRecord
from second_jet_contact_measure.distributed.spatial_partition import SpatialPartition


LATTICE_SHAPE = (12, 8, 6)
TRANSITIONS = ((2, 3), (3, 4), (4, 2))


def _save_source_shards(
    root: Path,
    canonical: torch.Tensor,
    owner_count: int,
) -> list[TensorRecord]:
    records = []
    for partition in SpatialPartition.all(LATTICE_SHAPE, owner_count):
        (x0, x1), (y0, y1), (z0, z1) = partition.bounds_xyz
        shard = canonical[:, z0:z1, y0:y1, x0:x1].contiguous()
        relative = f"source_{owner_count}/shard_{partition.spatial_rank:06d}.pt"
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"gx": shard}, path)
        records.append(
            TensorRecord(
                relative,
                "gx",
                [[x0, x1], [y0, y1], [z0, z1]],
                list(shard.shape),
                list(shard.shape),
                str(shard.dtype),
                list(shard.stride()),
                [0 for _ in shard.shape],
                partition.spatial_rank,
                partition.spatial_rank,
                "protocol5-reshard-validation",
                tensor_sha256(shard),
            )
        )
    return records


def _restore_target(
    root: Path,
    records: list[TensorRecord],
    owner_count: int,
) -> torch.Tensor:
    nx, ny, nz = LATTICE_SHAPE
    restored = torch.empty((1, nz, ny, nx, 3), dtype=torch.float32)
    for partition in SpatialPartition.all(LATTICE_SHAPE, owner_count):
        bounds = partition.bounds_xyz
        shard = restore_spatial_tensor(root, records, bounds, device="cpu")
        (x0, x1), (y0, y1), (z0, z1) = bounds
        restored[:, z0:z1, y0:y1, x0:x1].copy_(shard)
    return restored


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    nx, ny, nz = LATTICE_SHAPE
    canonical = torch.arange(
        nx * ny * nz * 3,
        dtype=torch.float32,
    ).reshape(1, nz, ny, nx, 3)
    results = []
    with TemporaryDirectory(prefix="protocol5_reshard_") as temporary:
        root = Path(temporary)
        for source_count, target_count in TRANSITIONS:
            records = _save_source_shards(root, canonical, source_count)
            restored = _restore_target(root, records, target_count)
            difference = restored.double() - canonical.double()
            relative_residual = float(
                2 * torch.linalg.vector_norm(difference)
                / (1 + torch.linalg.vector_norm(canonical.double()))
            )
            if relative_residual >= 1.0e-7:
                raise RuntimeError(
                    f"{source_count}-to-{target_count} reshard residual exceeded tolerance"
                )
            results.append(
                {
                    "source_spatial_owners": source_count,
                    "target_spatial_owners": target_count,
                    "relative_residual": relative_residual,
                    "target_exact": bool(torch.equal(restored, canonical)),
                }
            )
    report = {
        "status": "passed",
        "algorithm": "intersecting saved slices only",
        "complete_state_all_gather": False,
        "lattice_shape": list(LATTICE_SHAPE),
        "tolerance": 1.0e-7,
        "transitions": results,
    }
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
