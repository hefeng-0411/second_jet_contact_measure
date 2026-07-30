"""Evidence-based discovery of the physical MeshFleet artifact tree."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..errors import ArtifactSchemaError


MANDATORY_DIRECTORIES = ("renders", "mesh_normalized", "features", "ss_latents")
OPTIONAL_DIRECTORIES = ("renders_cond", "voxels")


@dataclass(frozen=True)
class ArchiveField:
    """One observed NumPy archive member."""

    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class ArtifactSchema:
    """Physical roots and observed schemas for a representative complete UID."""

    logical_dataset_root: Path
    dataset_physical_root: Path
    discovered_physical_roots: tuple[Path, ...]
    representative_uid: str
    transform_keys: tuple[str, ...]
    bounding_box_keys: tuple[str, ...]
    feature_fields: tuple[ArchiveField, ...]
    ss_fields: tuple[ArchiveField, ...]
    ply_header: tuple[str, ...] | None
    schema_hashes: tuple[tuple[str, str], ...]

    def to_jsonable(self) -> dict[str, object]:
        """Return a deterministic JSON-compatible representation."""
        result = asdict(self)
        result["logical_dataset_root"] = str(self.logical_dataset_root)
        result["dataset_physical_root"] = str(self.dataset_physical_root)
        result["discovered_physical_roots"] = [
            str(path) for path in self.discovered_physical_roots
        ]
        return result


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Hash a regular artifact using bounded host memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _physical_candidates(dataset_root: Path) -> list[Path]:
    resolved = dataset_root.expanduser().resolve(strict=True)
    candidates = [resolved]
    candidates.extend(
        sorted((path for path in resolved.iterdir() if path.is_dir()), key=lambda p: p.name.encode())
    )
    return candidates


def discover_physical_root(dataset_root: Path) -> Path:
    """Select the uniquely largest complete physical partition by UID evidence."""
    matches = [
        candidate
        for candidate in _physical_candidates(dataset_root)
        if all((candidate / name).is_dir() for name in MANDATORY_DIRECTORIES)
    ]
    if not matches:
        raise ArtifactSchemaError(
            f"artifact path={dataset_root!s}; observed candidate roots={[str(p) for p in matches]}; "
            f"required invariant=root containing {MANDATORY_DIRECTORIES}"
        )
    counts = {candidate: len(_complete_uids(candidate)) for candidate in matches}
    maximum = max(counts.values())
    selected = [candidate for candidate, count in counts.items() if count == maximum]
    if len(selected) != 1:
        raise ArtifactSchemaError(
            f"artifact path={dataset_root!s}; observed complete UID counts="
            f"{[(str(path), counts[path]) for path in matches]}; "
            "required invariant=unique largest physical partition or explicit dataset-root override"
        )
    return selected[0]


def _complete_uids(root: Path) -> list[str]:
    render_uids = {p.name for p in (root / "renders").iterdir() if p.is_dir()}
    bbox_uids = {p.name for p in (root / "mesh_normalized").iterdir() if p.is_dir()}
    feature_uids = {p.stem for p in (root / "features").glob("*.npz")}
    ss_uids = {p.stem for p in (root / "ss_latents").glob("*.npz")}
    return sorted(
        render_uids & bbox_uids & feature_uids & ss_uids,
        key=lambda uid: uid.encode(),
    )


def _archive_fields(path: Path) -> tuple[ArchiveField, ...]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            return tuple(
                ArchiveField(key, tuple(archive[key].shape), str(archive[key].dtype))
                for key in archive.files
            )
    except (OSError, ValueError, KeyError) as exc:
        raise ArtifactSchemaError(
            f"artifact path={path!s}; observed={exc!s}; required invariant=readable numeric npz"
        ) from exc


def _ply_header(path: Path) -> tuple[str, ...] | None:
    if not path.exists():
        return None
    lines: list[str] = []
    with path.open("rb") as handle:
        for _ in range(256):
            raw = handle.readline()
            if not raw:
                break
            line = raw.decode("ascii", errors="strict").rstrip("\r\n")
            lines.append(line)
            if line == "end_header":
                return tuple(lines)
    raise ArtifactSchemaError(
        f"artifact path={path!s}; observed header lines={len(lines)}; "
        "required invariant=PLY end_header within 256 lines"
    )


@lru_cache(maxsize=4)
def discover_artifact_schema(dataset_root: Path) -> ArtifactSchema:
    """Inspect actual JSON, NPZ, and PLY artifacts before parser fixation."""
    physical = discover_physical_root(dataset_root)
    discovered = tuple(
        candidate
        for candidate in _physical_candidates(dataset_root)
        if all((candidate / name).is_dir() for name in MANDATORY_DIRECTORIES)
    )
    uids = _complete_uids(physical)
    if not uids:
        raise ArtifactSchemaError(
            f"artifact path={physical!s}; observed complete UIDs=0; "
            "required invariant=mandatory artifact intersection nonempty"
        )
    uid = uids[0]
    transform_path = physical / "renders" / uid / "transforms.json"
    bbox_path = physical / "mesh_normalized" / uid / "bounding_box.json"
    try:
        transform = json.loads(transform_path.read_text(encoding="utf-8"))
        bbox = json.loads(bbox_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactSchemaError(
            f"uid={uid}; observed={exc!s}; required invariant=valid UTF-8 JSON"
        ) from exc
    schema_hashes = (
        (str(transform_path), sha256_file(transform_path)),
        (str(bbox_path), sha256_file(bbox_path)),
    )
    return ArtifactSchema(
        logical_dataset_root=dataset_root.absolute(),
        dataset_physical_root=physical,
        discovered_physical_roots=discovered,
        representative_uid=uid,
        transform_keys=tuple(sorted(transform)),
        bounding_box_keys=tuple(sorted(bbox)),
        feature_fields=_archive_fields(physical / "features" / f"{uid}.npz"),
        ss_fields=_archive_fields(physical / "ss_latents" / f"{uid}.npz"),
        ply_header=_ply_header(physical / "voxels" / f"{uid}.ply"),
        schema_hashes=schema_hashes,
    )
