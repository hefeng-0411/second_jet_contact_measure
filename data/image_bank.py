"""Deterministic RGBA decoding into channels-last pinned storage."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..profiling.nvtx import profile_range
from PIL import Image

from ..errors import ArtifactSchemaError, PinnedMemoryError
from .pinned_batch import asynchronous_to, empty_pinned


@dataclass(frozen=True)
class ImageBank:
    """Fixed-capacity RGBA frame bank and per-slot physical validity."""

    tensor: torch.Tensor
    frame_indices: tuple[int, ...]
    validity_mask: torch.Tensor
    height: int
    width: int


def _numeric_pngs(directory: Path) -> list[tuple[int, Path]]:
    files: list[tuple[int, Path]] = []
    for path in directory.glob("*.png"):
        if not path.stem.isdecimal():
            raise ArtifactSchemaError(
                f"artifact path={path!s}; observed stem={path.stem}; "
                "required invariant=decimal frame index"
            )
        files.append((int(path.stem), path))
    files.sort(key=lambda item: item[0])
    return files


def scan_image_validity_mask(
    directory: Path,
    expected_frames: int,
    expected_size: tuple[int, int],
) -> torch.Tensor:
    """Inspect fixed PNG slots without allocating the pinned image payload."""
    width, height = expected_size
    indexed = _numeric_pngs(directory) if directory.is_dir() else []
    duplicate_slots = len({index for index, _ in indexed}) != len(indexed)
    out_of_range = [
        index for index, _ in indexed if index < 0 or index >= expected_frames
    ]
    if duplicate_slots or out_of_range:
        raise ArtifactSchemaError(
            f"artifact path={directory!s}; observed duplicate={duplicate_slots}, "
            f"out_of_range={out_of_range[:16]}; required invariant=unique fixed-capacity slots"
        )
    validity = torch.zeros(expected_frames, dtype=torch.bool)
    for slot, path in indexed:
        try:
            with Image.open(path) as image:
                image.load()
                if image.size == (width, height):
                    validity[slot] = True
        except (OSError, ValueError):
            continue
    return validity.contiguous()


@profile_range("P1 decode")
def decode_image_bank(
    directory: Path,
    expected_frames: int,
    expected_size: tuple[int, int],
) -> ImageBank:
    """Decode available slots and zero-mask absent or unreadable PNG artifacts.

    ``expected_size`` is ``(width,height)`` and is part of the physical bank
    contract, so even a completely absent directory has an unambiguous tensor
    allocation. The returned tensor is always flattened-view rank four.
    """
    if expected_frames <= 0:
        raise ArtifactSchemaError(
            f"field=expected_frames; observed={expected_frames}; required invariant=positive"
        )
    width, height = expected_size
    if width <= 0 or height <= 0:
        raise ArtifactSchemaError(
            f"field=expected_size; observed={expected_size}; required invariant=positive"
        )
    indexed = _numeric_pngs(directory) if directory.is_dir() else []
    scanned_validity = scan_image_validity_mask(
        directory, expected_frames, expected_size
    )
    tensor = empty_pinned(
        (expected_frames, 4, height, width), torch.uint8, channels_last=True
    )
    tensor.zero_()
    validity = torch.zeros(expected_frames, dtype=torch.bool)
    for slot, path in indexed:
        if not scanned_validity[slot]:
            continue
        try:
            with Image.open(path) as image:
                rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
        except (OSError, ValueError):
            continue
        if rgba.shape != (height, width, 4):
            continue
        source = torch.from_numpy(rgba.copy()).permute(2, 0, 1).contiguous()
        tensor[slot, :3].copy_(source[:3])
        tensor[slot, 3].zero_()
        validity[slot] = True
    if not tensor.is_pinned() or not tensor.is_contiguous(memory_format=torch.channels_last):
        raise PinnedMemoryError(
            f"artifact path={directory!s}; observed pinned={tensor.is_pinned()}, "
            f"stride={tensor.stride()}; required invariant=pinned channels_last"
        )
    return ImageBank(
        tensor,
        tuple(range(expected_frames)),
        validity.contiguous(),
        height,
        width,
    )


def decode_full_image_bank(directory: Path, expected_frames: int = 150) -> ImageBank:
    """Decode the independent 512-square full bank with tolerant zero masking."""
    return decode_image_bank(directory, expected_frames, (512, 512))


def decode_conditioning_image_bank(
    directory: Path, expected_frames: int = 24
) -> ImageBank:
    """Decode the independent 1024-square conditioning bank."""
    return decode_image_bank(directory, expected_frames, (1024, 1024))


@profile_range("P1 H2D")
def transfer_view_slab(
    bank: ImageBank,
    indices: torch.Tensor,
    device: torch.device | str,
) -> torch.Tensor:
    """Gather deterministic INT64 view indices and transfer normalized BF16 RGBA."""
    if indices.dtype != torch.int64 or indices.device.type != "cpu" or indices.ndim != 1:
        raise ArtifactSchemaError(
            f"field=view indices; observed shape={tuple(indices.shape)}, dtype={indices.dtype}, "
            f"device={indices.device}; required invariant=CPU INT64 [S]"
        )
    gathered = bank.tensor.index_select(0, indices).contiguous(
        memory_format=torch.channels_last
    )
    if not gathered.is_pinned():
        pinned = empty_pinned(gathered.shape, gathered.dtype, channels_last=True)
        pinned.copy_(gathered)
        gathered = pinned
    result = asynchronous_to(
        gathered, device, torch.bfloat16, channels_last=True
    )
    return result.div_(255.0)
