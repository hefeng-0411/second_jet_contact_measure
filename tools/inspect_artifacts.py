"""Inspect the complete physical manifest and representative schemas."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from second_jet_contact_measure.config.paths import PathConfig
from second_jet_contact_measure.data.artifact_schema import (
    discover_artifact_schema,
    sha256_file,
)
from second_jet_contact_measure.data.uid_manifest import UIDArtifacts, build_uid_manifest
from second_jet_contact_measure.diagnostics.schema_report import schema_report


def _zip_keys(path: Path) -> tuple[str, ...]:
    with zipfile.ZipFile(path, "r") as archive:
        return tuple(sorted((Path(name).stem for name in archive.namelist()), key=str.encode))


def _archive_schema(path: Path) -> list[dict[str, object]]:
    with np.load(path, allow_pickle=False) as archive:
        return [
            {
                "name": name,
                "shape": list(archive[name].shape),
                "dtype": str(archive[name].dtype),
            }
            for name in archive.files
        ]


def _image_bank_schema(directory: Path | None) -> dict[str, object] | None:
    if directory is None:
        return None
    images = sorted(
        directory.glob("*.png"),
        key=lambda path: (
            0,
            int(path.stem),
        )
        if path.stem.isdecimal()
        else (1, path.name),
    )
    transforms_path = directory / "transforms.json"
    decoded = json.loads(transforms_path.read_text(encoding="utf-8"))
    result: dict[str, object] = {
        "root": str(directory),
        "image_count": len(images),
        "frame_count": len(decoded["frames"]),
        "transform_keys": sorted(decoded),
        "frame_keys": sorted(decoded["frames"][0]) if decoded["frames"] else [],
        "first_files": [path.name for path in images[:4]],
        "transform_sha256": sha256_file(transforms_path),
    }
    if images:
        with Image.open(images[0]) as image:
            result["first_image"] = {
                "name": images[0].name,
                "height": image.height,
                "width": image.width,
                "mode": image.mode,
                "channels": len(image.getbands()),
                "sha256": sha256_file(images[0]),
            }
    return result


def _camera_matrices(directory: Path) -> np.ndarray:
    decoded = json.loads((directory / "transforms.json").read_text(encoding="utf-8"))
    return np.asarray(
        [frame["transform_matrix"] for frame in decoded["frames"]],
        dtype=np.float64,
    )


def _camera_relation(left: Path, right: Path, tolerance: float = 1.0e-7) -> dict[str, object]:
    left_matrices = _camera_matrices(left)
    right_matrices = _camera_matrices(right)
    residual = np.linalg.norm(
        left_matrices[:, None] - right_matrices[None, :],
        axis=(2, 3),
    )
    nearest = residual.min(axis=1)
    return {
        "left": left.name,
        "right": right.name,
        "exact_overlap_count": int(np.count_nonzero(nearest <= tolerance)),
        "left_view_count": int(left_matrices.shape[0]),
        "right_view_count": int(right_matrices.shape[0]),
        "nearest_residual_min": float(nearest.min()),
        "nearest_residual_max": float(nearest.max()),
        "tolerance": tolerance,
    }


def _ply_header(path: Path) -> list[str]:
    header = []
    with path.open("rb") as handle:
        for _ in range(256):
            line = handle.readline().decode("ascii", errors="strict").rstrip("\r\n")
            header.append(line)
            if line == "end_header":
                break
    return header


def _representative_schema(entry: UIDArtifacts) -> dict[str, object]:
    banks = {
        "full": _image_bank_schema(entry.renders),
        "conditioning": _image_bank_schema(entry.renders_cond),
    }
    artifact_hashes = {
        str(entry.bounding_box): sha256_file(entry.bounding_box),
        str(entry.features): sha256_file(entry.features),
        str(entry.ss_latents): sha256_file(entry.ss_latents),
    }
    if entry.voxels is not None:
        artifact_hashes[str(entry.voxels)] = sha256_file(entry.voxels)
    for bank in banks.values():
        if bank is None:
            continue
        transform_path = Path(str(bank["root"])) / "transforms.json"
        artifact_hashes[str(transform_path)] = str(bank["transform_sha256"])
        first = bank.get("first_image")
        if isinstance(first, dict):
            first_path = Path(str(bank["root"])) / str(first["name"])
            artifact_hashes[str(first_path)] = str(first["sha256"])
    available = {
        "full": entry.renders,
        "conditioning": entry.renders_cond,
    }
    relations = []
    for left_name, right_name in (
        ("full", "conditioning"),
    ):
        left = available[left_name]
        right = available[right_name]
        if left is not None and right is not None:
            relation = _camera_relation(left, right)
            relation["left"] = left_name
            relation["right"] = right_name
            relations.append(relation)
    bounding_box = json.loads(entry.bounding_box.read_text(encoding="utf-8"))
    return {
        "uid": entry.uid,
        "image_banks": banks,
        "camera_relations": relations,
        "bounding_box": {
            "keys": sorted(bounding_box),
            "minimum": bounding_box["min"],
            "maximum": bounding_box["max"],
            "declared_width_height_length": [
                bounding_box["width"],
                bounding_box["height"],
                bounding_box["length"],
            ],
        },
        "features": _archive_schema(entry.features),
        "ss_latents": _archive_schema(entry.ss_latents),
        "ply": {
            "path": str(entry.voxels),
            "header": _ply_header(entry.voxels),
        }
        if entry.voxels is not None
        else None,
        "artifact_hashes": artifact_hashes,
    }


def inspect_all(paths: PathConfig) -> dict[str, object]:
    """Traverse every manifest UID without decoding large numeric payloads."""
    schema = discover_artifact_schema(paths.dataset_root)
    manifest = build_uid_manifest(schema)
    render_counts: Counter[int] = Counter()
    cond_counts: Counter[int] = Counter()
    transform_key_schemas: Counter[tuple[str, ...]] = Counter()
    bbox_key_schemas: Counter[tuple[str, ...]] = Counter()
    feature_zip_keys: Counter[tuple[str, ...]] = Counter()
    ss_zip_keys: Counter[tuple[str, ...]] = Counter()
    optional_ply_count = 0
    for entry in manifest.entries:
        transform = json.loads(entry.transforms.read_text(encoding="utf-8"))
        bbox = json.loads(entry.bounding_box.read_text(encoding="utf-8"))
        transform_key_schemas[tuple(sorted(transform))] += 1
        bbox_key_schemas[tuple(sorted(bbox))] += 1
        render_counts[sum(1 for _ in entry.renders.glob("*.png"))] += 1
        cond_counts[sum(1 for _ in entry.renders_cond.glob("*.png"))] += 1
        feature_zip_keys[_zip_keys(entry.features)] += 1
        ss_zip_keys[_zip_keys(entry.ss_latents)] += 1
        optional_ply_count += int(entry.voxels is not None)
    report = schema_report(schema, manifest)
    report["complete_scan"] = {
        "render_counts": dict(sorted(render_counts.items())),
        "conditioning_counts": dict(sorted(cond_counts.items())),
        "transform_key_schemas": [
            {"keys": list(keys), "count": count}
            for keys, count in sorted(transform_key_schemas.items())
        ],
        "bounding_box_key_schemas": [
            {"keys": list(keys), "count": count}
            for keys, count in sorted(bbox_key_schemas.items())
        ],
        "feature_zip_keys": [
            {"keys": list(keys), "count": count}
            for keys, count in sorted(feature_zip_keys.items())
        ],
        "ss_zip_keys": [
            {"keys": list(keys), "count": count}
            for keys, count in sorted(ss_zip_keys.items())
        ],
        "optional_ply_count": optional_ply_count,
    }
    if manifest.entries:
        positions = sorted({0, len(manifest.entries) // 2, len(manifest.entries) - 1})
        report["representative_samples"] = [
            _representative_schema(manifest.entries[position]) for position in positions
        ]
    report["resolved_conventions"] = {
        "artifact_affine": "x_artifact = scale * x_raw + offset",
        "camera_input": (
            "Blender OpenGL camera-to-world; negate camera y and z axes for OpenCV rays"
        ),
        "intrinsics": (
            "per-frame horizontal camera_angle_x with square pixels, zero skew, "
            "and image center principal point"
        ),
        "feature_coordinate_order": (
            "NPZ indices are x,y,z; canonical packed order is b,z,y,x with values "
            "kept in exact row correspondence before stable sorting"
        ),
        "structured_latent_order": (
            "mean is dense C,Nx,Ny,Nz with x,y,z spatial axes; canonical packed "
            "coordinates are b,z,y,x"
        ),
        "ply_positions": "binary-little-endian float x,y,z in artifact coordinates",
    }
    return report


def main() -> int:
    """Parse paths, inspect all UIDs, and print or save JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    paths = PathConfig.from_sources(config_file=arguments.config)
    report = inspect_all(paths)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        print(payload, end="")
    else:
        arguments.output.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
