"""Canonical packing for verified feature and structured-latent archives."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..profiling.nvtx import profile_range
from ..errors import SparseArchiveError


@dataclass(frozen=True)
class CanonicalArchive:
    """INT32 ``[M,4]`` ``(b,z,y,x)`` coordinates and padded BF16 values."""

    coordinates: torch.Tensor
    positions_normalized: torch.Tensor
    values: torch.Tensor
    offsets: torch.Tensor
    logical_channels: int
    lattice_shape: tuple[int, int, int]
    validity_mask: torch.Tensor


def _padded_channels(channels: int) -> int:
    if channels <= 0:
        raise SparseArchiveError(
            f"field=channels; observed={channels}; required invariant=positive"
        )
    return 16 * ((channels + 15) // 16)


def _stable_order_xyz(coordinates: torch.Tensor) -> torch.Tensor:
    """Stable byte-independent row order by ``(z,y,x)``."""
    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise SparseArchiveError(
            f"field=coordinates; observed shape={tuple(coordinates.shape)}; "
            "required invariant=[M,3]"
        )
    rows = coordinates.cpu().numpy()
    order = np.lexsort((rows[:, 0], rows[:, 1], rows[:, 2]))
    return torch.from_numpy(order.astype(np.int64, copy=False)).contiguous()


def lattice_centers(coordinates_xyz: torch.Tensor, lattice_shape: Sequence[int]) -> torch.Tensor:
    """Map integer ``[M,3]`` lattice cells to centers in ``[-1,1]^3``."""
    shape = torch.tensor(tuple(lattice_shape), dtype=torch.float32)
    if shape.shape != (3,) or (shape <= 0).any():
        raise SparseArchiveError(
            f"field=lattice_shape; observed={tuple(lattice_shape)}; required invariant=positive [3]"
        )
    if coordinates_xyz.ndim != 2 or coordinates_xyz.shape[1] != 3:
        raise SparseArchiveError(
            f"field=coordinates; observed shape={tuple(coordinates_xyz.shape)}; "
            "required invariant=[M,3]"
        )
    if (coordinates_xyz < 0).any() or (
        coordinates_xyz >= shape.to(torch.int32)
    ).any():
        raise SparseArchiveError(
            f"field=coordinates; observed min/max={coordinates_xyz.amin(0).tolist()}/"
            f"{coordinates_xyz.amax(0).tolist()}; required invariant=inside {shape.tolist()}"
        )
    return (-1.0 + 2.0 * (coordinates_xyz.float() + 0.5) / shape).contiguous()


def _pack_values(values: torch.Tensor) -> tuple[torch.Tensor, int]:
    if values.ndim != 2 or not torch.isfinite(values).all():
        raise SparseArchiveError(
            f"field=values; observed shape={tuple(values.shape)}, finite={torch.isfinite(values).all().item()}; "
            "required invariant=finite [M,C]"
        )
    logical = values.shape[1]
    padded = _padded_channels(logical)
    packed = torch.zeros((values.shape[0], padded), dtype=torch.bfloat16)
    packed[:, :logical] = values.to(torch.bfloat16)
    return packed.contiguous(), logical


@profile_range("P1 sparse archive load")
def load_feature_archives(
    paths: Sequence[Path],
    lattice_shape: tuple[int, int, int] = (64, 64, 64),
    logical_channels_expected: int = 1024,
) -> CanonicalArchive:
    """Load available feature archives and zero-mask absent per-UID artifacts."""
    all_coordinates: list[torch.Tensor] = []
    all_positions: list[torch.Tensor] = []
    all_values: list[torch.Tensor] = []
    offsets = [0]
    validity = torch.zeros(len(paths), dtype=torch.bool)
    for batch, path in enumerate(paths):
        if not path.is_file():
            offsets.append(offsets[-1])
            continue
        try:
            with np.load(path, allow_pickle=False) as archive:
                if set(archive.files) != {"indices", "patchtokens"}:
                    raise SparseArchiveError(
                        f"artifact path={path!s}; observed keys={archive.files}; "
                        "required invariant=indices and patchtokens"
                    )
                xyz = torch.from_numpy(np.asarray(archive["indices"], dtype=np.int32)).contiguous()
                values = torch.from_numpy(np.asarray(archive["patchtokens"], dtype=np.float32)).contiguous()
        except (OSError, ValueError) as exc:
            raise SparseArchiveError(
                f"artifact path={path!s}; observed={exc!s}; required invariant=readable feature npz"
            ) from exc
        if xyz.shape[0] != values.shape[0]:
            raise SparseArchiveError(
                f"artifact path={path!s}; observed rows={xyz.shape[0]}/{values.shape[0]}; "
                "required invariant=coordinate-feature correspondence"
            )
        order = _stable_order_xyz(xyz)
        xyz = xyz.index_select(0, order).contiguous()
        values = values.index_select(0, order).contiguous()
        packed, channels = _pack_values(values)
        if logical_channels_expected != channels:
            raise SparseArchiveError(
                f"artifact path={path!s}; observed channels={channels}; "
                f"required invariant=verified feature channels={logical_channels_expected}"
            )
        batch_column = torch.full((xyz.shape[0], 1), batch, dtype=torch.int32)
        zyx = xyz.index_select(1, torch.tensor([2, 1, 0])).contiguous()
        all_coordinates.append(torch.cat((batch_column, zyx), dim=1).contiguous())
        all_positions.append(lattice_centers(xyz, lattice_shape))
        all_values.append(packed)
        offsets.append(offsets[-1] + xyz.shape[0])
        validity[batch] = True
    padded_channels = _padded_channels(logical_channels_expected)
    return CanonicalArchive(
        torch.cat(all_coordinates).contiguous()
        if all_coordinates
        else torch.empty((0, 4), dtype=torch.int32),
        torch.cat(all_positions).contiguous()
        if all_positions
        else torch.empty((0, 3), dtype=torch.float32),
        torch.cat(all_values).contiguous()
        if all_values
        else torch.empty((0, padded_channels), dtype=torch.bfloat16),
        torch.tensor(offsets, dtype=torch.int64),
        logical_channels_expected,
        lattice_shape,
        validity.contiguous(),
    )


def load_ss_archives(
    paths: Sequence[Path],
    lattice_shape_expected: tuple[int, int, int] = (16, 16, 16),
    logical_channels_expected: int = 8,
) -> CanonicalArchive:
    """Canonicalize available dense latents and mask absent per-UID archives."""
    all_coordinates: list[torch.Tensor] = []
    all_positions: list[torch.Tensor] = []
    all_values: list[torch.Tensor] = []
    offsets = [0]
    validity = torch.zeros(len(paths), dtype=torch.bool)
    for batch, path in enumerate(paths):
        if not path.is_file():
            offsets.append(offsets[-1])
            continue
        try:
            with np.load(path, allow_pickle=False) as archive:
                if archive.files != ["mean"]:
                    raise SparseArchiveError(
                        f"artifact path={path!s}; observed keys={archive.files}; "
                        "required invariant=single mean field"
                    )
                dense = torch.from_numpy(np.asarray(archive["mean"], dtype=np.float32)).contiguous()
        except (OSError, ValueError) as exc:
            raise SparseArchiveError(
                f"artifact path={path!s}; observed={exc!s}; required invariant=readable ss npz"
            ) from exc
        if dense.ndim != 4 or not torch.isfinite(dense).all():
            raise SparseArchiveError(
                f"artifact path={path!s}; observed shape={tuple(dense.shape)}, "
                f"finite={torch.isfinite(dense).all().item()}; required invariant=finite [C,Nx,Ny,Nz]"
            )
        channels = dense.shape[0]
        lattice_shape = tuple(int(value) for value in dense.shape[1:])
        if (
            lattice_shape_expected != lattice_shape
            or logical_channels_expected != channels
        ):
            raise SparseArchiveError(
                f"artifact path={path!s}; observed C/shape={channels}/{lattice_shape}; "
                "required invariant=verified structured-latent "
                f"identity={logical_channels_expected}/{lattice_shape_expected}"
            )
        x, y, z = torch.meshgrid(
            torch.arange(lattice_shape[0], dtype=torch.int32),
            torch.arange(lattice_shape[1], dtype=torch.int32),
            torch.arange(lattice_shape[2], dtype=torch.int32),
            indexing="ij",
        )
        xyz = torch.stack((x.reshape(-1), y.reshape(-1), z.reshape(-1)), dim=1).contiguous()
        values = dense.permute(1, 2, 3, 0).reshape(-1, channels).contiguous()
        order = _stable_order_xyz(xyz)
        xyz = xyz.index_select(0, order).contiguous()
        values = values.index_select(0, order).contiguous()
        packed, _ = _pack_values(values)
        batch_column = torch.full((xyz.shape[0], 1), batch, dtype=torch.int32)
        zyx = xyz.index_select(1, torch.tensor([2, 1, 0])).contiguous()
        all_coordinates.append(torch.cat((batch_column, zyx), dim=1).contiguous())
        all_positions.append(lattice_centers(xyz, lattice_shape))
        all_values.append(packed)
        offsets.append(offsets[-1] + xyz.shape[0])
        validity[batch] = True
    padded_channels = _padded_channels(logical_channels_expected)
    return CanonicalArchive(
        torch.cat(all_coordinates).contiguous()
        if all_coordinates
        else torch.empty((0, 4), dtype=torch.int32),
        torch.cat(all_positions).contiguous()
        if all_positions
        else torch.empty((0, 3), dtype=torch.float32),
        torch.cat(all_values).contiguous()
        if all_values
        else torch.empty((0, padded_channels), dtype=torch.bfloat16),
        torch.tensor(offsets, dtype=torch.int64),
        logical_channels_expected,
        lattice_shape_expected,
        validity.contiguous(),
    )
