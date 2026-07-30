"""Verified ASCII and binary PLY vertex-position ingestion."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from ..errors import ArtifactSchemaError


@dataclass(frozen=True)
class VoxelBatch:
    """Optional normalized FP32 vertex points and INT64 object offsets."""

    points: torch.Tensor | None
    offsets: torch.Tensor | None
    present: torch.Tensor


_PLY_TYPES = {
    "char": ("b", 1),
    "uchar": ("B", 1),
    "short": ("h", 2),
    "ushort": ("H", 2),
    "int": ("i", 4),
    "uint": ("I", 4),
    "float": ("f", 4),
    "double": ("d", 8),
}


def read_ply_positions(path: Path) -> torch.Tensor:
    """Read only verified vertex ``x,y,z`` properties into FP32 CPU ``[M,3]``."""
    with path.open("rb") as handle:
        header: list[str] = []
        for _ in range(256):
            raw = handle.readline()
            if not raw:
                break
            line = raw.decode("ascii", errors="strict").rstrip("\r\n")
            header.append(line)
            if line == "end_header":
                break
        if not header or header[0] != "ply" or header[-1] != "end_header":
            raise ArtifactSchemaError(
                f"artifact path={path!s}; observed header boundary invalid; "
                "required invariant=PLY header"
            )
        format_lines = [line for line in header if line.startswith("format ")]
        vertex_lines = [line for line in header if line.startswith("element vertex ")]
        if len(format_lines) != 1 or len(vertex_lines) != 1:
            raise ArtifactSchemaError(
                f"artifact path={path!s}; observed format/vertex lines={format_lines}/{vertex_lines}; "
                "required invariant=one each"
            )
        encoding = format_lines[0].split()[1]
        count = int(vertex_lines[0].split()[2])
        properties: list[tuple[str, str]] = []
        in_vertices = False
        for line in header:
            if line.startswith("element "):
                in_vertices = line.startswith("element vertex ")
            elif in_vertices and line.startswith("property "):
                tokens = line.split()
                if len(tokens) != 3 or tokens[1] not in _PLY_TYPES:
                    raise ArtifactSchemaError(
                        f"artifact path={path!s}; observed property={line}; "
                        "required invariant=scalar supported vertex property"
                    )
                properties.append((tokens[1], tokens[2]))
        names = [name for _, name in properties]
        if names[:3] != ["x", "y", "z"]:
            raise ArtifactSchemaError(
                f"artifact path={path!s}; observed properties={names}; "
                "required invariant=x,y,z as first vertex properties"
            )
        if encoding == "ascii":
            rows = []
            for row_index in range(count):
                values = handle.readline().decode("ascii", errors="strict").split()
                if len(values) < len(properties):
                    raise ArtifactSchemaError(
                        f"artifact path={path!s}; vertex={row_index}; observed fields={len(values)}; "
                        f"required invariant={len(properties)}"
                    )
                rows.append([float(values[0]), float(values[1]), float(values[2])])
            points = torch.tensor(rows, dtype=torch.float32)
        elif encoding in {"binary_little_endian", "binary_big_endian"}:
            endian = "<" if encoding == "binary_little_endian" else ">"
            row_format = endian + "".join(_PLY_TYPES[data_type][0] for data_type, _ in properties)
            row_bytes = struct.calcsize(row_format)
            payload = handle.read(row_bytes * count)
            if len(payload) != row_bytes * count:
                raise ArtifactSchemaError(
                    f"artifact path={path!s}; observed payload bytes={len(payload)}; "
                    f"required invariant={row_bytes * count}"
                )
            rows = np.empty((count, 3), dtype=np.float32)
            for row_index, values in enumerate(struct.iter_unpack(row_format, payload)):
                rows[row_index] = values[:3]
            points = torch.from_numpy(rows).contiguous()
        else:
            raise ArtifactSchemaError(
                f"artifact path={path!s}; observed format={encoding}; "
                "required invariant=ASCII or binary endian PLY"
            )
    if not torch.isfinite(points).all():
        raise ArtifactSchemaError(
            f"artifact path={path!s}; field=positions; observed nonfinite; "
            "required invariant=finite"
        )
    return points.contiguous()


def load_optional_voxels(
    paths: Sequence[Path | None],
    artifact_to_normalized: Sequence[torch.Tensor],
) -> VoxelBatch:
    """Load optional PLYs and transform homogeneous artifact points to ``xi``."""
    if len(paths) != len(artifact_to_normalized):
        raise ArtifactSchemaError(
            f"field=voxel batch; observed lengths={len(paths)}/{len(artifact_to_normalized)}; "
            "required invariant=identity"
        )
    points: list[torch.Tensor] = []
    offsets = [0]
    present = torch.zeros(len(paths), dtype=torch.bool)
    for batch, (path, affine) in enumerate(zip(paths, artifact_to_normalized)):
        if path is None:
            offsets.append(offsets[-1])
            continue
        raw = read_ply_positions(path)
        if affine.shape != (4, 4) or affine.dtype != torch.float32:
            raise ArtifactSchemaError(
                f"field=artifact_to_normalized; observed shape={tuple(affine.shape)}, "
                f"dtype={affine.dtype}; required invariant=FP32 [4,4]"
            )
        normalized = (raw @ affine[:3, :3].T + affine[:3, 3]).contiguous()
        points.append(normalized)
        offsets.append(offsets[-1] + raw.shape[0])
        present[batch] = True
    return VoxelBatch(
        torch.cat(points).contiguous() if points else None,
        torch.tensor(offsets, dtype=torch.int64) if points else None,
        present,
    )
