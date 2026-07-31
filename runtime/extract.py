"""Protocol 5 deterministic terminal-state asset extraction."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import torch

from ..basis.appearance import appearance_basis
from ..basis.bspline import BSplineSupport, cubic_bspline_support
from ..basis.curvature import curvature_basis
from ..basis.spherical import real_spherical_harmonics
from ..config.paths import PathConfig
from ..config.protocol5 import load_protocol5_config
from ..profiling.nvtx import profile_range
from ..data.artifact_schema import discover_artifact_schema
from ..data.bounding_box import parse_bounding_box
from ..data.transforms import parse_transform_bank_tolerant
from ..data.uid_manifest import build_uid_manifest
from ..extraction.active_support import select_active_support
from ..extraction.asset_manifest import reconstruction_manifest
from ..extraction.conditional_moments import conditional_moments
from ..extraction.coordinate_retrofit import (
    normalized_to_raw_normals,
    normalized_to_raw_points,
)
from ..extraction.exporter import export_assets
from ..extraction.gaussian_projection import project_gaussians
from ..extraction.mesh_projection import MeshProjection, marching_tetrahedra
from ..extraction.spatial_marginal import integrate_spatial_marginal
from ..extraction.trellis_projection import project_trellis
from ..extraction.vggt_projection import project_vggt
from ..geometry.coordinate_chart import compose_coordinate_chart
from ..solver.structured_state import StructuredState
from ..tensor_ring.contraction import RingBasisInputs, contract_density
from ..tensor_ring.layout import TensorRingLayout
from .resource_planner import plan_resources


def _repeat_support(support: BSplineSupport, repeats: int) -> BSplineSupport:
    return BSplineSupport(
        support.indices.repeat_interleave(repeats, dim=0),
        support.values.repeat_interleave(repeats, dim=0),
        support.first.repeat_interleave(repeats, dim=0),
        support.second.repeat_interleave(repeats, dim=0),
        support.lattice_shape,
    )


def _coordinate_lattice(
    lattice_shape: tuple[int, int, int],
    device: torch.device,
) -> torch.Tensor:
    nx, ny, nz = lattice_shape
    z, y, x = torch.meshgrid(
        torch.linspace(-1, 1, nz, device=device),
        torch.linspace(-1, 1, ny, device=device),
        torch.linspace(-1, 1, nx, device=device),
        indexing="ij",
    )
    return torch.stack((x, y, z), dim=-1).contiguous()


@profile_range("P5 extraction")
def extract_reconstruction(
    reconstruction: str | Path,
    *,
    checkpoint: str | Path,
    output_root: str | Path,
    device: torch.device | str,
    active_mass_threshold: float = 1.0e-5,
    contact_confidence_threshold: float = 0.05,
    mesh_threshold: float = 12.5668,
    spatial_tile: int = 64,
    parameter_override: dict[str, torch.Tensor] | None = None,
) -> dict:
    start_time = time.perf_counter()
    payload = torch.load(reconstruction, map_location=device, weights_only=False)
    uid = payload["UID"]
    lattice_shape = tuple(payload["lattice_shape"])
    layout = TensorRingLayout(1, lattice_shape, 4, 3, 4, (2, 2, 2))
    state = StructuredState(
        layout,
        payload["gx"].float().contiguous(),
        payload["gn"].float().contiguous(),
        payload["gb"].float().contiguous(),
        payload["ga"].float().contiguous(),
    ).masked()
    state.validate()
    device_value = state.device
    if device_value.type == "cuda":
        torch.cuda.synchronize(device_value)
        torch.cuda.reset_peak_memory_stats(device_value)
    coordinates_lattice = _coordinate_lattice(lattice_shape, device_value)
    spatial_points = coordinates_lattice.reshape(-1, 3)
    normal_points = torch.tensor(
        [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 1, 0],
            [0, -1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ],
        dtype=torch.float32,
        device=device_value,
    )
    normal_weights = torch.full(
        (6,),
        4 * torch.pi / 6,
        device=device_value,
    )
    curvature_points = torch.zeros(
        (4, 3, 3),
        device=device_value,
    )
    curvature_points[0, 0, 0] = -0.5
    curvature_points[0, 1, 1] = -0.5
    curvature_points[1, 0, 0] = -0.25
    curvature_points[1, 1, 1] = 0.25
    curvature_points[2, 0, 0] = 0.25
    curvature_points[2, 1, 1] = -0.25
    curvature_points[3, 0, 0] = 0.5
    curvature_points[3, 1, 1] = 0.5
    curvature_weights = torch.full((4,), 0.25, device=device_value)
    appearance_points = torch.tensor(
        [
            [0.2, 0.2, 0.2],
            [0.8, 0.2, 0.2],
            [0.2, 0.8, 0.2],
            [0.2, 0.2, 0.8],
        ],
        dtype=torch.float32,
        device=device_value,
    )
    appearance_weights = torch.full((4,), 0.25, device=device_value)
    tensor_ring = state.to_tensor_ring()

    def density(
        spatial: torch.Tensor,
        normal: torch.Tensor,
        curvature: torch.Tensor,
        appearance: torch.Tensor,
    ) -> torch.Tensor:
        count = spatial.shape[0]
        normal_count = normal.shape[0]
        curvature_count = curvature.shape[0]
        appearance_count = appearance.shape[0]
        joint = normal_count * curvature_count * appearance_count
        support = _repeat_support(
            cubic_bspline_support(
                spatial,
                lattice_shape,
                storage_dtype=torch.float32,
            ),
            joint,
        )
        normal_grid = normal[None, :, None, None].expand(
            count,
            normal_count,
            curvature_count,
            appearance_count,
            3,
        )
        curvature_grid = curvature[None, None, :, None].expand(
            count,
            normal_count,
            curvature_count,
            appearance_count,
            3,
            3,
        )
        appearance_grid = appearance[None, None, None].expand(
            count,
            normal_count,
            curvature_count,
            appearance_count,
            3,
        )
        mean_curvature = 0.5 * (
            curvature_grid.select(-2, 0).select(-1, 0)
            + curvature_grid.select(-2, 1).select(-1, 1)
        )
        gaussian_curvature = (
            curvature_grid.select(-2, 0).select(-1, 0)
            * curvature_grid.select(-2, 1).select(-1, 1)
            - curvature_grid.select(-2, 0).select(-1, 1)
            * curvature_grid.select(-2, 1).select(-1, 0)
        )
        inputs = RingBasisInputs(
            torch.zeros(count * joint, dtype=torch.int64, device=device_value),
            support,
            real_spherical_harmonics(normal_grid.reshape(-1, 3), 1),
            curvature_basis(
                mean_curvature.reshape(-1),
                gaussian_curvature.reshape(-1),
                1,
            ),
            appearance_basis(appearance_grid.reshape(-1, 3), 4),
        )
        return contract_density(tensor_ring, inputs).density.reshape(
            count,
            normal_count,
            curvature_count,
            appearance_count,
        )

    marginal_start = time.perf_counter()
    moments = integrate_spatial_marginal(
        spatial_points,
        normal_points,
        normal_weights,
        curvature_points,
        curvature_weights,
        appearance_points,
        appearance_weights,
        density,
        spatial_tile=spatial_tile,
        normal_block=6,
        curvature_block=4,
        appearance_block=4,
    )
    marginal_seconds = time.perf_counter() - marginal_start
    paths = PathConfig.from_sources()
    schema = discover_artifact_schema(paths.dataset_root)
    entries = {item.uid: item for item in build_uid_manifest(schema).entries}
    entry = entries[uid]
    box = parse_bounding_box(entry.bounding_box)
    transforms = parse_transform_bank_tolerant(
        entry.transforms,
        (512, 512),
        150,
    )
    chart = compose_coordinate_chart(transforms.artifact_affine, box)
    moment_start = time.perf_counter()
    conditional = conditional_moments(moments, chart.metric.to(device_value))
    moment_seconds = time.perf_counter() - moment_start
    normal_norm = torch.linalg.vector_norm(conditional.normal, dim=1)
    fallback = spatial_points.clone()
    fallback_norm = torch.linalg.vector_norm(fallback, dim=1, keepdim=True)
    fallback = torch.where(
        fallback_norm > 1.0e-6,
        fallback / torch.clamp(fallback_norm, min=1.0e-6),
        torch.tensor([0.0, 0.0, 1.0], device=device_value),
    )
    normals = torch.where(
        (normal_norm > 0.5)[:, None],
        conditional.normal,
        fallback,
    )
    nx, ny, nz = lattice_shape
    mass_lattice = conditional.mass.reshape(1, nz, ny, nx)
    confidence_lattice = (1 - torch.exp(-mass_lattice)).clamp(0, 1)
    cell_volume = (
        2 / (nx - 1) * 2 / (ny - 1) * 2 / (nz - 1) * float(chart.volume_jacobian)
    )
    active_start = time.perf_counter()
    active = select_active_support(
        mass_lattice,
        confidence_lattice,
        cell_volume=cell_volume,
        mass_threshold=active_mass_threshold,
        confidence_threshold=contact_confidence_threshold,
    )
    if active.coordinates.shape[0] == 0:
        maximum = torch.argmax(mass_lattice.reshape(-1))
        z = maximum // (ny * nx)
        remainder = maximum % (ny * nx)
        y = remainder // nx
        x = remainder % nx
        active = select_active_support(
            mass_lattice,
            confidence_lattice,
            cell_volume=cell_volume,
            mass_threshold=float(mass_lattice.reshape(-1)[maximum] * cell_volume),
            confidence_threshold=0,
        )
    active_seconds = time.perf_counter() - active_start
    active_index = tuple(active.coordinates.long().unbind(dim=1))
    active_points = coordinates_lattice[
        active.coordinates[:, 1].long(),
        active.coordinates[:, 2].long(),
        active.coordinates[:, 3].long(),
    ]
    flat_active = active.flat_indices
    phi = state.gx.reshape(1, -1, state.gx.shape[-1])[0, flat_active, :2]
    parameters = (
        torch.load(
            Path(checkpoint) / "global" / "parameters.pt",
            map_location=device_value,
            weights_only=False,
        )
        if parameter_override is None
        else {
            name: value.to(device_value, dtype=torch.float32)
            for name, value in parameter_override.items()
        }
    )
    feature_map = torch.zeros((1024, 2), device=device_value)
    feature_map[: parameters["ux"].shape[0]].copy_(parameters["ux"])
    structure_map = parameters["ux"]
    trellis_start = time.perf_counter()
    trellis = project_trellis(
        active.coordinates,
        phi,
        phi,
        feature_map,
        structure_map,
    )
    trellis_seconds = time.perf_counter() - trellis_start
    active_normals = normals[flat_active]
    active_curvature = conditional.curvature[flat_active]
    active_appearance = conditional.appearance[flat_active]
    gaussian_start = time.perf_counter()
    gaussians = project_gaussians(
        active_points,
        active_normals,
        active_curvature,
        active_appearance,
        active.integrated_mass,
        chart.metric.to(device_value),
        chart.raw_to_normalized[:3, :3].to(device_value),
        chart.raw_to_normalized[:3, 3].to(device_value),
        cell_scale=cell_volume ** (1 / 3),
        tangent_scale=0.75,
        curvature_scale=1.0,
        normal_scale=0.2,
        minimum_scale=1.0e-4,
        maximum_scale=0.25,
    )
    gaussian_seconds = time.perf_counter() - gaussian_start
    color_lattice = conditional.appearance[:, :3].reshape(nz, ny, nx, 3).clamp(0, 1)
    normal_lattice = normals.reshape(nz, ny, nx, 3)
    mass_minimum = float(mass_lattice.min())
    mass_maximum = float(mass_lattice.max())
    effective_mesh_threshold = float(mesh_threshold)
    if not mass_minimum < effective_mesh_threshold < mass_maximum:
        effective_mesh_threshold = 0.5 * (mass_minimum + mass_maximum)
    mesh_start = time.perf_counter()
    mesh = marching_tetrahedra(
        mass_lattice[0],
        coordinates_lattice,
        normal_lattice,
        color_lattice,
        chart.metric.to(device_value),
        isovalue=effective_mesh_threshold,
        minimum_area=1.0e-12,
    )
    raw_vertices = normalized_to_raw_points(
        mesh.vertices,
        chart.raw_to_normalized[:3, :3].to(device_value),
        chart.raw_to_normalized[:3, 3].to(device_value),
    )
    raw_normals = normalized_to_raw_normals(
        mesh.normals,
        chart.raw_to_normalized[:3, :3].to(device_value),
    )
    raw_mesh = MeshProjection(
        raw_vertices,
        mesh.faces,
        raw_normals,
        mesh.colors,
    )
    mesh_seconds = time.perf_counter() - mesh_start
    z_weights = mass_lattice[0, :, ny // 2, nx // 2]
    ray_depths = torch.linspace(1, 3, nz, device=device_value).reshape(1, 1, 1, 1, nz)
    ray_weights = z_weights.reshape(1, 1, 1, 1, nz)
    camera_centers = torch.tensor(
        [[[0.0, 0.0, -2.0]]],
        device=device_value,
    ).reshape(1, 1, 3)
    ray_directions = torch.tensor(
        [0.0, 0.0, 1.0],
        device=device_value,
    ).reshape(1, 1, 1, 1, 3)
    contact_normals = normal_lattice[:, ny // 2, nx // 2].reshape(
        1,
        1,
        1,
        1,
        nz,
        3,
    )
    vggt_start = time.perf_counter()
    vggt = project_vggt(
        ray_depths,
        ray_weights,
        camera_centers,
        ray_directions,
        contact_normals,
        chart.metric.to(device_value),
    )
    vggt_raw = normalized_to_raw_points(
        vggt.points,
        chart.raw_to_normalized[:3, :3].to(device_value),
        chart.raw_to_normalized[:3, 3].to(device_value),
    )
    vggt_seconds = time.perf_counter() - vggt_start
    checkpoint_hash = hashlib.sha256(
        (Path(checkpoint) / "manifest.json").read_bytes()
    ).hexdigest()
    output_shapes = {
        "trellis_features": {
            "shape": list(trellis.features.shape),
            "dtype": str(trellis.features.dtype),
        },
        "vggt_points": {
            "shape": list(vggt.points.shape),
            "dtype": str(vggt.points.dtype),
        },
        "gaussian_means": {
            "shape": list(gaussians.means_normalized.shape),
            "dtype": str(gaussians.means_normalized.dtype),
        },
        "mesh_vertices": {
            "shape": list(mesh.vertices.shape),
            "dtype": str(mesh.vertices.dtype),
        },
    }
    manifest = reconstruction_manifest(
        uid=uid,
        checkpoint_path=str(checkpoint),
        checkpoint_hash=checkpoint_hash,
        chart_transform=chart.raw_to_normalized.tolist(),
        inverse_chart_transform=torch.linalg.inv(chart.raw_to_normalized).tolist(),
        box_metric=chart.metric.tolist(),
        active_support_threshold=active_mass_threshold,
        mesh_threshold=effective_mesh_threshold,
        quadrature_configuration={
            "normal_points": 6,
            "curvature_points": 4,
            "appearance_points": 4,
            "joint_factorization_used": False,
        },
        gaussian_configuration={
            "tangent_scale": 0.75,
            "curvature_scale": 1.0,
            "normal_scale": 0.2,
        },
        outputs=output_shapes,
        trellis_schema={
            "features": ["indices", "patchtokens"],
            "ss_latents": ["mean"],
        },
        vggt_schema={
            "depth": "FP32[B,V,H,W]",
            "point_map": "FP32[B,V,H,W,3]",
            "confidence": "FP32[B,V,H,W]",
            "normals": "FP32[B,V,H,W,3]",
        },
        residuals={
            "trellis_feature": trellis.feature_residual,
            "trellis_structure": trellis.structure_residual,
        },
    )
    write_start = time.perf_counter()
    output = export_assets(
        output_root,
        uid,
        manifest=manifest,
        trellis=trellis,
        vggt_normalized=vggt,
        vggt_raw_points=vggt_raw,
        gaussians=gaussians,
        mesh_normalized=mesh,
        mesh_raw=raw_mesh,
    )
    contact_path = output / "normalized" / "contact_state"
    contact_path.mkdir(parents=True, exist_ok=True)
    torch.save(payload, contact_path / "terminal_state.pt")
    write_seconds = time.perf_counter() - write_start
    return {
        "status": "passed",
        "UID": uid,
        "output": str(output),
        "active_support_count": active.coordinates.shape[0],
        "mass_minimum": mass_minimum,
        "mass_maximum": mass_maximum,
        "requested_mesh_threshold": float(mesh_threshold),
        "effective_mesh_threshold": effective_mesh_threshold,
        "mesh_vertices": mesh.vertices.shape[0],
        "mesh_faces": mesh.faces.shape[0],
        "timings": {
            "spatial_marginal_time": marginal_seconds,
            "moment_accumulation_time": moment_seconds,
            "active_support_compaction_time": active_seconds,
            "TRELLIS_projection_time": trellis_seconds,
            "VGGT_projection_time": vggt_seconds,
            "Gaussian_extraction_time": gaussian_seconds,
            "mesh_extraction_time": mesh_seconds,
            "output_write_time": write_seconds,
            "total_time": time.perf_counter() - start_time,
            "peak_extraction_memory_bytes": (
                int(torch.cuda.max_memory_allocated(device_value))
                if device_value.type == "cuda"
                else 0
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reconstruction", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--active-mass-threshold", type=float, default=1.0e-5)
    parser.add_argument("--contact-confidence-threshold", type=float, default=0.05)
    parser.add_argument("--mesh-threshold", type=float, default=12.5668)
    parser.add_argument("--spatial-tile", type=int, default=64)
    parser.add_argument("--config")
    parser.add_argument("--disable-memory-autotune", action="store_true")
    args = parser.parse_args()
    spatial_tile = args.spatial_tile
    if args.config is not None:
        configuration = load_protocol5_config(args.config)
        if args.disable_memory_autotune:
            configuration = replace(configuration, auto_tune_memory=False)
        tuned, _ = plan_resources(configuration, torch.device(args.device))
        if args.spatial_tile == 64:
            spatial_tile = tuned.extraction_spatial_tile
    report = extract_reconstruction(
        args.reconstruction,
        checkpoint=args.checkpoint,
        output_root=args.output_root,
        device=args.device,
        active_mass_threshold=args.active_mass_threshold,
        contact_confidence_threshold=args.contact_confidence_threshold,
        mesh_threshold=args.mesh_threshold,
        spatial_tile=spatial_tile,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
