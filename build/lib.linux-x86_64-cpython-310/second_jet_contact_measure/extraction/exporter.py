"""Atomic tensor, NPZ, JSON, and PLY asset export."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import torch

from .gaussian_projection import GaussianProjection
from .mesh_projection import MeshProjection
from .trellis_projection import TrellisProjection
from .vggt_projection import VGGTProjection


def _save_torch(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())


def _write_mesh_ply(path: Path, mesh: MeshProjection) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    vertices = mesh.vertices.detach().cpu()
    normals = mesh.normals.detach().cpu()
    colors = mesh.colors.detach().cpu()
    faces = mesh.faces.detach().cpu()
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {vertices.shape[0]}\n")
        for field in ("x", "y", "z", "nx", "ny", "nz"):
            handle.write(f"property float {field}\n")
        for field in ("red", "green", "blue"):
            handle.write(f"property uchar {field}\n")
        handle.write(f"element face {faces.shape[0]}\n")
        handle.write("property list uchar int vertex_indices\nend_header\n")
        for vertex, normal, color in zip(vertices, normals, colors):
            values = [
                *[float(value) for value in vertex],
                *[float(value) for value in normal],
                *[int(value) for value in color],
            ]
            handle.write(" ".join(map(str, values)) + "\n")
        for face in faces:
            handle.write("3 " + " ".join(str(int(value)) for value in face) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_gaussian_ply(path: Path, projection: GaussianProjection, raw: bool) -> None:
    means = projection.means_raw if raw else projection.means_normalized
    covariance = projection.covariance_raw if raw else projection.covariance_normalized
    means = means.detach().cpu()
    covariance = covariance.detach().cpu()
    colors = projection.colors.detach().cpu()
    opacity = projection.opacity.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="ascii") as handle:
        handle.write("ply\nformat ascii 1.0\n")
        handle.write(f"element vertex {means.shape[0]}\n")
        for field in (
            "x", "y", "z", "cov_xx", "cov_xy", "cov_xz",
            "cov_yy", "cov_yz", "cov_zz", "red", "green", "blue", "opacity",
        ):
            handle.write(f"property float {field}\n")
        handle.write("end_header\n")
        for mean, cov, color, alpha in zip(means, covariance, colors, opacity):
            values = [
                *[float(value) for value in mean],
                float(cov[0, 0]),
                float(cov[0, 1]),
                float(cov[0, 2]),
                float(cov[1, 1]),
                float(cov[1, 2]),
                float(cov[2, 2]),
                *[float(value) for value in color],
                float(alpha[0]),
            ]
            handle.write(" ".join(map(str, values)) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def export_assets(
    root: str | Path,
    uid: str,
    *,
    manifest: dict,
    trellis: TrellisProjection,
    vggt_normalized: VGGTProjection,
    vggt_raw_points: torch.Tensor,
    gaussians: GaussianProjection,
    mesh_normalized: MeshProjection,
    mesh_raw: MeshProjection,
    structured_lattice_shape: tuple[int, int, int] = (16, 16, 16),
) -> Path:
    output = Path(root) / uid
    normalized = output / "normalized"
    raw = output / "raw"
    trellis_path = normalized / "trellis"
    trellis_path.mkdir(parents=True, exist_ok=True)
    feature_zyx = trellis.feature_coordinates[:, 1:].cpu().to(torch.int64)
    feature_xyz = feature_zyx[:, [2, 1, 0]].to(torch.uint8).numpy()
    np.savez(
        trellis_path / "features.npz",
        indices=feature_xyz,
        patchtokens=trellis.features.float().cpu().numpy().astype(np.float16),
    )
    channels = trellis.structure_latents.shape[1]
    dense = torch.zeros(
        (channels,) + structured_lattice_shape,
        dtype=torch.float32,
    )
    if trellis.structure_coordinates.numel():
        source = trellis.structure_coordinates[:, 1:].cpu().float()
        source_max = torch.clamp(source.amax(dim=0), min=1)
        target = torch.round(
            source
            / source_max
            * torch.tensor(
                [
                    structured_lattice_shape[2] - 1,
                    structured_lattice_shape[1] - 1,
                    structured_lattice_shape[0] - 1,
                ]
            )
        ).long()
        values = trellis.structure_latents.float().cpu()
        for coordinate, value in zip(target, values):
            z, y, x = [int(item) for item in coordinate]
            dense[:, x, y, z] = value
    np.savez(
        trellis_path / "ss_latents.npz",
        mean=dense.numpy(),
    )
    _save_torch(
        trellis_path / "sparse_coordinates.pt",
        {
            "features": trellis.feature_coordinates.cpu(),
            "ss_latents": trellis.structure_coordinates.cpu(),
        },
    )
    for base, projection, points in (
        (normalized / "vggt", vggt_normalized, vggt_normalized.points),
        (raw / "vggt", vggt_normalized, vggt_raw_points),
    ):
        _save_torch(base / "depth.pt", projection.depth.cpu())
        _save_torch(base / "point_map.pt", points.cpu())
        _save_torch(base / "confidence.pt", projection.confidence.cpu())
        _save_torch(base / "normals.pt", projection.normals.cpu())
    gaussian_payload = {
        "means_normalized": gaussians.means_normalized.cpu(),
        "covariance_normalized": gaussians.covariance_normalized.cpu(),
        "means_raw": gaussians.means_raw.cpu(),
        "covariance_raw": gaussians.covariance_raw.cpu(),
        "colors": gaussians.colors.cpu(),
        "opacity": gaussians.opacity.cpu(),
        "scales": gaussians.scales.cpu(),
        "rotations": gaussians.rotations.cpu(),
    }
    _save_torch(normalized / "gaussians" / "gaussians.pt", gaussian_payload)
    _save_torch(raw / "gaussians" / "gaussians.pt", gaussian_payload)
    _write_gaussian_ply(normalized / "gaussians" / "gaussians.ply", gaussians, False)
    _write_gaussian_ply(raw / "gaussians" / "gaussians.ply", gaussians, True)
    _save_torch(normalized / "mesh" / "mesh.pt", mesh_normalized)
    _save_torch(raw / "mesh" / "mesh.pt", mesh_raw)
    _write_mesh_ply(normalized / "mesh" / "mesh.ply", mesh_normalized)
    _write_mesh_ply(raw / "mesh" / "mesh.ply", mesh_raw)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "reconstruction_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return output
