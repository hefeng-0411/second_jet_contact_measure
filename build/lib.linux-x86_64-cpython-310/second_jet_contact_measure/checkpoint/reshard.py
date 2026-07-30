"""Slice-only process-grid-independent spatial restoration."""

from __future__ import annotations

from pathlib import Path

import torch

from .schema import TensorRecord
from .tensor_index import intersecting_records


def restore_spatial_tensor(
    checkpoint_root: Path,
    records: list[TensorRecord] | tuple[TensorRecord],
    new_bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    *,
    device: torch.device | str,
) -> torch.Tensor:
    selected = intersecting_records(records, new_bounds)
    if not selected:
        raise RuntimeError("new spatial owner has no checkpoint intersection")
    (nx0, nx1), (ny0, ny1), (nz0, nz1) = new_bounds
    sample_shape = selected[0].physical_shape
    prefix = sample_shape[:-4]
    suffix = sample_shape[-1:]
    output_shape = prefix + [nz1 - nz0, ny1 - ny0, nx1 - nx0] + suffix
    dtype_name = selected[0].dtype.split(".")[-1]
    dtype = getattr(torch, dtype_name)
    output = torch.empty(output_shape, dtype=dtype, device=device)
    coverage = torch.zeros(
        (nz1 - nz0, ny1 - ny0, nx1 - nx0),
        dtype=torch.int8,
        device=device,
    )
    for record in selected:
        payload = torch.load(
            checkpoint_root / record.path,
            map_location=device,
            weights_only=False,
        )
        tensor = payload[record.tensor_name]
        (sx0, sx1), (sy0, sy1), (sz0, sz1) = record.global_lattice_bounds
        ix0, ix1 = max(nx0, sx0), min(nx1, sx1)
        iy0, iy1 = max(ny0, sy0), min(ny1, sy1)
        iz0, iz1 = max(nz0, sz0), min(nz1, sz1)
        source_slice = (
            slice(None),
            slice(iz0 - sz0, iz1 - sz0),
            slice(iy0 - sy0, iy1 - sy0),
            slice(ix0 - sx0, ix1 - sx0),
            slice(None),
        )
        target_slice = (
            slice(None),
            slice(iz0 - nz0, iz1 - nz0),
            slice(iy0 - ny0, iy1 - ny0),
            slice(ix0 - nx0, ix1 - nx0),
            slice(None),
        )
        output[target_slice].copy_(tensor[source_slice])
        coverage[
            iz0 - nz0 : iz1 - nz0,
            iy0 - ny0 : iy1 - ny0,
            ix0 - nx0 : ix1 - nx0,
        ].add_(1)
    if not bool(torch.all(coverage == 1)):
        raise RuntimeError("resharded spatial coverage is incomplete or overlapping")
    return output.contiguous()
