"""Stable UID manifests with tolerant paths and explicit missing-artifact state."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .artifact_schema import ArtifactSchema


@dataclass(frozen=True)
class UIDArtifacts:
    """Resolved immutable paths for one active object, whether present or missing."""

    uid: str
    renders: Path
    transforms: Path
    renders_cond: Path
    conditioning_transforms: Path
    bounding_box: Path
    features: Path
    ss_latents: Path
    voxels: Path | None
    missing_artifacts: tuple[str, ...]


@dataclass(frozen=True)
class UIDManifest:
    """Bytewise-ordered active objects and render-only orphan diagnostics."""

    physical_root: Path
    entries: tuple[UIDArtifacts, ...]
    excluded: tuple[tuple[str, tuple[str, ...]], ...]

    @property
    def uids(self) -> tuple[str, ...]:
        """Return stable bytewise UID order."""
        return tuple(entry.uid for entry in self.entries)


def _bytewise_names(paths: list[Path]) -> list[str]:
    return sorted((path.name for path in paths), key=lambda name: name.encode())


@lru_cache(maxsize=4)
def build_uid_manifest(schema: ArtifactSchema) -> UIDManifest:
    """Retain the 1,357 archive-backed UIDs and record missing paths without filtering.

    The feature/structured-latent union is the stable active UID universe in the
    physical snapshot. Render-only orphan directories remain diagnostic
    exclusions. Every expected path for an active UID is retained even when the
    file or directory is currently absent.
    """
    root = schema.dataset_physical_root
    render_names = _bytewise_names([p for p in (root / "renders").iterdir() if p.is_dir()])
    bbox_names = {
        path.name for path in (root / "mesh_normalized").iterdir() if path.is_dir()
    }
    feature_names = {path.stem for path in (root / "features").glob("*.npz")}
    ss_names = {path.stem for path in (root / "ss_latents").glob("*.npz")}
    candidates = feature_names | ss_names
    entries: list[UIDArtifacts] = []
    excluded = [
        (uid, ("outside_archive_uid_universe",))
        for uid in sorted((set(render_names) | bbox_names) - candidates, key=str.encode)
    ]
    for uid in sorted(candidates, key=lambda item: item.encode()):
        paths = {
            "transforms": root / "renders" / uid / "transforms.json",
            "bounding_box": root / "mesh_normalized" / uid / "bounding_box.json",
            "features": root / "features" / f"{uid}.npz",
            "ss_latents": root / "ss_latents" / f"{uid}.npz",
        }
        conditioning_directory = root / "renders_cond" / uid
        expected = {
            **paths,
            "renders": root / "renders" / uid,
            "renders_cond": conditioning_directory,
            "conditioning_transforms": conditioning_directory / "transforms.json",
        }
        missing = tuple(
            name
            for name, path in expected.items()
            if not (path.is_dir() if name.startswith("renders") else path.is_file())
        )
        full_slots = {
            int(path.stem)
            for path in (root / "renders" / uid).glob("*.png")
            if path.stem.isdecimal()
        }
        conditioning_slots = {
            int(path.stem)
            for path in conditioning_directory.glob("*.png")
            if path.stem.isdecimal()
        }
        slot_gaps = (
            ("full_image_slots",)
            if full_slots != set(range(150))
            else ()
        ) + (
            ("conditioning_image_slots",)
            if conditioning_slots != set(range(24))
            else ()
        )
        missing = missing + slot_gaps
        entries.append(
            UIDArtifacts(
                uid=uid,
                renders=root / "renders" / uid,
                transforms=paths["transforms"],
                renders_cond=conditioning_directory,
                conditioning_transforms=conditioning_directory / "transforms.json",
                bounding_box=paths["bounding_box"],
                features=paths["features"],
                ss_latents=paths["ss_latents"],
                voxels=(root / "voxels" / f"{uid}.ply")
                if (root / "voxels" / f"{uid}.ply").is_file()
                else None,
                missing_artifacts=missing,
            )
        )
    return UIDManifest(root, tuple(entries), tuple(excluded))
