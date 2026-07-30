"""Execute reference, physical-schema, and hardware gates for Protocol 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from second_jet_contact_measure.bridges.trellis_environment import (
    TrellisEnvironmentBridge,
)
from second_jet_contact_measure.bridges.vggt_geometry import VGGTGeometryBridge
from second_jet_contact_measure.config.paths import PathConfig
from second_jet_contact_measure.data.artifact_schema import discover_artifact_schema
from second_jet_contact_measure.data.bounding_box import parse_bounding_box
from second_jet_contact_measure.data.ply_support import read_ply_positions
from second_jet_contact_measure.data.sparse_archives import (
    load_feature_archives,
    load_ss_archives,
)
from second_jet_contact_measure.data.transforms import parse_transform_bank
from second_jet_contact_measure.data.uid_manifest import build_uid_manifest
from second_jet_contact_measure.diagnostics.environment_report import (
    collect_environment_report,
)
from second_jet_contact_measure.diagnostics.gpu_topology_report import (
    collect_gpu_topology,
)
from second_jet_contact_measure.geometry.coordinate_chart import compose_coordinate_chart
from second_jet_contact_measure.geometry.image_jets import derivative_kernels
from second_jet_contact_measure.geometry.jacobian_checks import check_ray_jvp
from second_jet_contact_measure.geometry.rays import metric_normalized_rays
from second_jet_contact_measure.errors import SJCMError


def _gate(name: str, operation: object, failures: list[dict[str, str]]) -> object | None:
    try:
        return operation()  # type: ignore[operator]
    except (
        SJCMError,
        OSError,
        RuntimeError,
        ValueError,
        TypeError,
        KeyError,
        ImportError,
    ) as exc:
        failures.append({"gate": name, "exception": type(exc).__name__, "message": str(exc)})
        return None


def validate(paths: PathConfig) -> dict[str, object]:
    """Run deterministic checks and preserve every observed failure."""
    failures: list[dict[str, str]] = []
    residuals: dict[str, float] = {}
    environment = collect_environment_report()
    topology = collect_gpu_topology()
    if environment.python_executable != str(Path(environment.conda_prefix or "") / "bin" / "python"):
        failures.append(
            {
                "gate": "conda_interpreter",
                "exception": "EnvironmentError",
                "message": (
                    f"observed python={environment.python_executable}; "
                    f"required={(Path(environment.conda_prefix or '') / 'bin' / 'python')!s}"
                ),
            }
        )
    if not environment.cuda_available or environment.cuda_device_count < 2:
        failures.append(
            {
                "gate": "a6000_visibility",
                "exception": "HardwareTopologyError",
                "message": (
                    f"observed cuda_available={environment.cuda_available}, "
                    f"device_count={environment.cuda_device_count}; required at least 2"
                ),
            }
        )
    schema = _gate(
        "artifact_schema",
        lambda: discover_artifact_schema(paths.dataset_root),
        failures,
    )
    manifest = (
        _gate("uid_manifest", lambda: build_uid_manifest(schema), failures)
        if schema is not None
        else None
    )
    representative = manifest.entries[0] if manifest is not None and manifest.entries else None
    box = (
        _gate(
            "bounding_box",
            lambda: parse_bounding_box(representative.bounding_box),
            failures,
        )
        if representative is not None
        else None
    )
    transform = (
        _gate(
            "transforms",
            lambda: parse_transform_bank(representative.transforms, (512, 512)),
            failures,
        )
        if representative is not None
        else None
    )
    conditioning_transform = (
        _gate(
            "conditioning_transforms",
            lambda: parse_transform_bank(
                representative.conditioning_transforms, (1024, 1024)
            ),
            failures,
        )
        if representative is not None
        else None
    )
    if box is not None:
        lower = box.normalize(box.minimum)
        upper = box.normalize(box.maximum)
        residuals["bbox_min_infinity"] = float((lower + 1.0).abs().max())
        residuals["bbox_max_infinity"] = float((upper - 1.0).abs().max())
        delta = torch.tensor([0.37, -0.22, 0.61], dtype=torch.float32)
        physical = box.denormalize(delta) - box.denormalize(torch.zeros(3))
        residuals["metric_length"] = float(
            (physical.square().sum() - delta @ box.metric @ delta).abs()
        )
    if box is not None and transform is not None:
        chart = compose_coordinate_chart(transform.artifact_affine, box)
        rays = metric_normalized_rays(
            transform.intrinsics[:2],
            transform.camera_to_world_cv[:2],
            chart.artifact_to_normalized,
            chart.metric,
            8,
            8,
        )
        ray_norm = torch.einsum(
            "vhwi,ij,vhwj->vhw", rays.directions, chart.metric, rays.directions
        )
        residuals["ray_metric_unit"] = float((ray_norm - 1.0).abs().max())
        generator = torch.Generator().manual_seed(17)
        q = torch.randn((32, 3), generator=generator)
        vector = torch.randn((32, 3), generator=generator)
        check = check_ray_jvp(q, chart.metric, vector)
        residuals["ray_jvp_absolute"] = check.absolute
        residuals["ray_jvp_relative"] = check.relative
    if transform is not None and conditioning_transform is not None:
        overlap_residual = torch.linalg.matrix_norm(
            conditioning_transform.camera_to_world_opengl[:, None]
            - transform.camera_to_world_opengl[None, :],
            dim=(-2, -1),
        )
        residuals["independent_camera_exact_overlap_count"] = float(
            (overlap_residual.amin(dim=1) <= 1.0e-7).sum()
        )
        if residuals["independent_camera_exact_overlap_count"] != 0.0:
            failures.append(
                {
                    "gate": "independent_view_manifolds",
                    "exception": "ArtifactSchemaError",
                    "message": "conditioning and full cameras unexpectedly overlap",
                }
            )
    kernels = derivative_kernels()
    locations = torch.tensor([-1.0, 0.0, 1.0])
    residuals["first_sum"] = float(kernels.first.sum().abs())
    residuals["first_moment"] = float((kernels.first @ locations - 1.0).abs())
    residuals["second_sum"] = float(kernels.second.sum().abs())
    residuals["second_first_moment"] = float((kernels.second @ locations).abs())
    residuals["second_second_moment"] = float(
        (kernels.second @ locations.square() - 2.0).abs()
    )
    feature = (
        _gate(
            "features_archive",
            lambda: load_feature_archives([representative.features]),
            failures,
        )
        if representative is not None
        else None
    )
    ss = (
        _gate(
            "ss_archive",
            lambda: load_ss_archives([representative.ss_latents]),
            failures,
        )
        if representative is not None
        else None
    )
    ply = (
        _gate(
            "ply",
            lambda: read_ply_positions(representative.voxels),
            failures,
        )
        if representative is not None and representative.voxels is not None
        else None
    )
    trellis_snapshot = (
        Path("/mnt/sda/hf/.cache/huggingface/hub/models--microsoft--TRELLIS-image-large")
    )
    trellis = _gate(
        "trellis_bridge",
        lambda: TrellisEnvironmentBridge(
            paths.trellis_root,
            paths.trellis_inference_entry,
            trellis_snapshot,
        ).inspect(),
        failures,
    )
    vggt_snapshot_root = Path(
        "/mnt/sda/hf/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots"
    )
    snapshots = sorted(vggt_snapshot_root.glob("*"), key=lambda path: path.name.encode())
    vggt = (
        _gate(
            "vggt_bridge",
            lambda: VGGTGeometryBridge(paths.vggt_root, snapshots[0]).inspect(),
            failures,
        )
        if snapshots
        else None
    )
    return {
        "status": "complete" if not failures else "blocked",
        "environment": environment.to_jsonable(),
        "gpu_topology": topology.to_jsonable(),
        "schema": schema.to_jsonable() if schema is not None else None,
        "manifest_complete_count": len(manifest.entries) if manifest is not None else 0,
        "manifest_excluded_count": len(manifest.excluded) if manifest is not None else 0,
        "feature_shape": list(feature.values.shape) if feature is not None else None,
        "ss_shape": list(ss.values.shape) if ss is not None else None,
        "ply_shape": list(ply.shape) if ply is not None else None,
        "trellis_checkpoint_count": len(trellis.cached_checkpoints) if trellis is not None else 0,
        "vggt_checkpoint": str(vggt.checkpoint) if vggt is not None else None,
        "residuals": residuals,
        "failures": failures,
    }


def main() -> int:
    """Run all gates and save the exact JSON result when requested."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    paths = PathConfig.from_sources(config_file=arguments.config)
    report = validate(paths)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if arguments.output is None:
        print(payload, end="")
    else:
        arguments.output.write_text(payload, encoding="utf-8")
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
