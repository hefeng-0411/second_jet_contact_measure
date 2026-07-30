"""Reproducible Protocol 5 baseline manifest and repeated-measurement summary."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess

from ..config.paths import PathConfig
from ..config.protocol5 import load_protocol5_config
from ..data.artifact_schema import discover_artifact_schema
from ..data.uid_manifest import build_uid_manifest
from ..profiling.report import atomic_profile_report
from .protocol6_transaction import (
    authorize_runtime,
    load_transaction,
    update_transaction_record,
)


def _canonical_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def _tree_hash(path: Path) -> str:
    digest = hashlib.sha256()
    for item in sorted(
        (candidate for candidate in path.rglob("*") if candidate.is_file()),
        key=lambda candidate: candidate.relative_to(path).as_posix().encode(),
    ):
        relative = item.relative_to(path).as_posix()
        digest.update(relative.encode())
        with item.open("rb") as handle:
            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _statistics(values: list[float]) -> dict[str, object]:
    if not values:
        return {
            "samples": [],
            "mean": None,
            "median": None,
            "standard_deviation": None,
            "minimum": None,
            "maximum": None,
        }
    return {
        "samples": values,
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "standard_deviation": statistics.pstdev(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def _timing_summary(reports: list[dict]) -> dict[str, dict[str, object]]:
    keys = sorted(
        {
            key
            for report in reports
            for key in report.get("training_timings", {})
        }
    )
    return {
        key: _statistics(
            [
                float(report["training_timings"][key])
                for report in reports
                if key in report.get("training_timings", {})
            ]
        )
        for key in keys
    }


def _metric_summary(reports: list[dict]) -> dict[str, dict[str, object]]:
    result: dict[str, dict[str, object]] = {}
    mapping = {
        "PSNR": "global_pixel_weighted_psnr",
        "SSIM": "mean_ssim",
        "LPIPS": "mean_lpips",
    }
    for manifold in ("eval_70", "eval_90"):
        result[manifold] = {
            name: _statistics(
                [
                    float(report["metrics"][manifold][field])
                    for report in reports
                ]
            )
            for name, field in mapping.items()
        }
    return result


def freeze_baseline(
    root: str | Path,
    transaction_id: str,
    report_paths: list[str | Path],
    *,
    output: str | Path,
) -> dict[str, object]:
    project = Path(root).resolve()
    transaction = authorize_runtime(
        project,
        transaction_id,
        purpose="Protocol 5 baseline freeze",
    )
    if transaction is None:
        raise RuntimeError("baseline freeze requires an open Protocol 6 transaction")
    reports = [
        json.loads(Path(report).read_text(encoding="utf-8"))
        for report in report_paths
    ]
    if not reports or any(report.get("status") != "passed" for report in reports):
        raise RuntimeError("baseline reports are missing or failed")
    paths = PathConfig.from_sources()
    schema = discover_artifact_schema(paths.dataset_root)
    manifest = build_uid_manifest(schema)
    schema_value = schema.to_jsonable()
    uid_manifest_value = [
        {
            "uid": entry.uid,
            "missing_artifacts": list(entry.missing_artifacts),
        }
        for entry in manifest.entries
    ]
    configs = {
        str(world_size): load_protocol5_config(
            project / "configs" / f"a6000_{world_size}gpu.yaml"
        )
        for world_size in (2, 3, 4)
    }
    training_manifest_value = {
        "uids": list(manifest.uids),
        "global_seed": 505,
        "epochs": 1,
        "batch_sizes": {
            size: config.batch_size for size, config in configs.items()
        },
    }
    checkpoints = {
        str(report["world_size"]): {
            "path": report["checkpoint"],
            "tree_sha256": _tree_hash(Path(report["checkpoint"])),
        }
        for report in reports
    }
    topology = subprocess.check_output(
        ["nvidia-smi", "topo", "-m"], text=True
    )
    selected_environment = {
        key: value
        for key, value in sorted(os.environ.items())
        if key.startswith("NCCL_") or key in {"CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS"}
    }
    by_world: dict[str, list[dict]] = {}
    for report in reports:
        by_world.setdefault(str(report["world_size"]), []).append(report)
    baseline = {
        "status": "passed",
        "transaction_id": transaction_id,
        "mode": "strict_deterministic",
        "base_state_file_hash": transaction.base_state_file_hash,
        "base_contract_hashes": transaction.base_contract_hashes,
        "exact_source_hashes": transaction.base_source_hashes,
        "dataset_schema_hash": _canonical_hash(schema_value),
        "dataset_schema": schema_value,
        "training_manifest_hash": _canonical_hash(training_manifest_value),
        "training_manifest": training_manifest_value,
        "evaluation_uid_manifest_hash": _canonical_hash(uid_manifest_value),
        "evaluation_uid_manifest": sorted(
            {report["UID"] for report in reports}
        ),
        "retained_uid_count": len(manifest.entries),
        "conditioning_view_selections": sorted(
            {
                tuple(
                    report["metrics"]["eval_70"]["conditioning_view_indices"]
                )
                for report in reports
            }
        ),
        "evaluation_view_selections": {
            manifold: sorted(
                {
                    tuple(report["metrics"][manifold]["evaluation_view_indices"])
                    for report in reports
                }
            )
            for manifold in ("eval_70", "eval_90")
        },
        "global_seed": 505,
        "per_rank_seeds": {
            str(world_size): [505 for _ in range(world_size)]
            for world_size in (2, 3, 4)
        },
        "precision_policy": {
            "coordinates": "FP32",
            "solver": "FP32",
            "metrics": "FP32 with exact configured accumulation",
            "TF32": False,
        },
        "gpu_topology": topology,
        "nccl_environment": selected_environment,
        "batch_sizes": {
            size: config.batch_size for size, config in configs.items()
        },
        "view_microbatch_sizes": {
            size: config.view_microbatch for size, config in configs.items()
        },
        "solver_tolerances": {
            "Newton": 1.0e-6,
            "Newton_max_iterations": 6,
            "GMRES": 1.0e-7,
            "GMRES_restart": 12,
            "GMRES_max_iterations": 40,
        },
        "tensor_ring_ranks": {
            "logical": [2, 2, 2],
            "distributed_physical": 16,
        },
        "quadrature_orders": {
            "contact": 8,
            "representation": "fixed_width",
        },
        "checkpoints": checkpoints,
        "measurements": {
            world: {
                "run_count": len(values),
                "elapsed_seconds": _statistics(
                    [float(value["elapsed_seconds"]) for value in values]
                ),
                "training": _timing_summary(values),
                "evaluation": _metric_summary(values),
                "extraction_total_seconds": _statistics(
                    [
                        float(value["extraction"]["timings"]["total_time"])
                        for value in values
                    ]
                ),
                "output_write_seconds": _statistics(
                    [
                        float(
                            value["extraction"]["timings"]["output_write_time"]
                        )
                        for value in values
                    ]
                ),
                "peak_training_cuda_bytes": _statistics(
                    [
                        float(value["training_peak_cuda_bytes_rank0"])
                        for value in values
                    ]
                ),
                "peak_extraction_cuda_bytes": _statistics(
                    [
                        float(value["extraction"]["timings"][
                            "peak_extraction_memory_bytes"
                        ])
                        for value in values
                    ]
                ),
            }
            for world, values in sorted(by_world.items())
        },
        "baseline_reports": [str(Path(path).resolve()) for path in report_paths],
    }
    baseline_hash = atomic_profile_report(output, baseline)
    baseline["report_sha256"] = baseline_hash
    update_transaction_record(
        project,
        {
            "baseline_manifest": {
                "path": str(Path(output).resolve()),
                "sha256": baseline_hash,
                "status": "passed",
            }
        },
    )
    return baseline
