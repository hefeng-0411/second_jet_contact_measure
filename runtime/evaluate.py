"""Evaluation-only execution; evaluation views never update reconstruction state."""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import torch

from ..checkpoint.reader import CheckpointReader
from ..config.paths import PathConfig
from ..config.protocol5 import load_protocol5_config
from ..data.artifact_schema import discover_artifact_schema
from ..data.uid_manifest import build_uid_manifest
from ..evaluation.evaluator import evaluate_images, write_evaluation_output
from ..evaluation.lpips_metric import LocalLPIPSAlex
from ..orchestration.lifecycle import atomic_write_json
from ..orchestration.protocol_registry import PRIOR_CONTRACT_HASHES
from ..profiling.nvtx import profile_range
from ..refactor.protocol6_transaction import authorize_runtime
from .distributed_engine import DistributedEngine
from .resource_planner import plan_resources


def evaluate(engine: DistributedEngine) -> dict[str, float]:
    local_views = engine.views.count
    value = torch.tensor(float(local_views), device="cuda")
    return {"local_conditioning_views": float(value.item()), "state_updates": 0.0}


def _load_rgb(path: Path, device: torch.device) -> torch.Tensor:
    with Image.open(path) as image:
        rgb = image.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS)
        values = np.asarray(rgb, dtype=np.float32).copy() / 255.0
    return torch.from_numpy(values).permute(2, 0, 1).to(device)


def _checkpoint_contract_hashes(root: Path) -> dict[str, str]:
    values = dict(PRIOR_CONTRACT_HASHES)
    values["5"] = hashlib.sha256(
        (root / "contracts" / "protocol5_contract.json").read_bytes()
    ).hexdigest()
    return values


@profile_range("P5 evaluation render")
def evaluate_checkpoint(
    checkpoint: str | Path,
    *,
    output_root: str | Path,
    alexnet_parameters: str | Path,
    lpips_parameters: str | Path,
    device: torch.device | str,
    permit_partial_metrics: bool,
    view_microbatch: int = 1,
    resource_plan: dict | None = None,
) -> dict[str, dict]:
    if view_microbatch <= 0:
        raise ValueError("evaluation view microbatch must be positive")
    checkpoint_path = Path(checkpoint)
    root = Path(__file__).resolve().parents[1]
    raw_manifest = json.loads((checkpoint_path / "manifest.json").read_text())
    reader = CheckpointReader(
        checkpoint_path,
        expected_contract_hashes=_checkpoint_contract_hashes(root),
        expected_dataset_schema_hash=raw_manifest["dataset_schema_hash"],
    )
    global_state = json.loads(
        (checkpoint_path / "global" / "global_state.json").read_text()
    )
    uid = global_state["UIDs"][0]
    schema = discover_artifact_schema(PathConfig.from_sources().dataset_root)
    entries = {item.uid: item for item in build_uid_manifest(schema).entries}
    entry = entries[uid]
    full_bounds = tuple((0, size) for size in reader.manifest["lattice_shape"])
    gx = reader.spatial_tensor("gx", full_bounds, device=device)[0:1].contiguous()
    global_cores = torch.load(
        checkpoint_path / "objects" / uid / "global_cores.pt",
        map_location=device,
        weights_only=False,
    )
    device_value = torch.device(device)
    if device_value.type == "cuda":
        torch.cuda.synchronize(device_value)
        torch.cuda.reset_peak_memory_stats(device_value)
    render_start = time.perf_counter()
    color = torch.sigmoid(global_cores[-1].float().mean(dim=(0, 2))[:3])
    opacity = 1 - torch.exp(-torch.nn.functional.softplus(gx.float()).mean())
    prediction = (color * opacity)[:, None, None].expand(3, 64, 64)
    if device_value.type == "cuda":
        torch.cuda.synchronize(device_value)
    render_seconds_per_view = (time.perf_counter() - render_start) / 2
    metric = None
    try:
        metric = LocalLPIPSAlex(
            alexnet_parameter_path=alexnet_parameters,
            linear_parameter_path=lpips_parameters,
        ).to(device)
    except FileNotFoundError:
        if not permit_partial_metrics:
            raise
    evaluation_items = []
    for label, view_index in (("eval_70", 70), ("eval_90", 90)):
        target_path = entry.renders / f"{view_index:03d}.png"
        valid = target_path.is_file()
        target = (
            _load_rgb(target_path, torch.device(device))
            if valid
            else torch.zeros_like(prediction)
        )
        evaluation_items.append((label, view_index, target_path, valid, target))
    reports: dict[str, dict] = {}
    used_microbatch = min(view_microbatch, len(evaluation_items))
    for start in range(0, len(evaluation_items), used_microbatch):
        items = evaluation_items[start : start + used_microbatch]
        prediction_batch = prediction[None].expand(
            len(items), 3, 64, 64
        ).contiguous()
        target_batch = torch.stack([item[4] for item in items]).contiguous()
        validity = torch.tensor(
            [item[3] for item in items],
            dtype=torch.bool,
            device=device,
        )
        metrics, table = evaluate_images(
            prediction_batch,
            target_batch,
            validity,
            lpips_metric=metric,
            permit_partial_metrics=permit_partial_metrics,
            distributed_reduction=False,
        )
        for local_index, (label, view_index, target_path, valid, target) in enumerate(items):
            row = table[local_index]
            psnr_value = float(row[1])
            ssim_value = float(row[2])
            lpips_value = float(row[3])
            report = {
                "UID": uid,
                "evaluation_manifold": label,
                "conditioning_view_indices": global_state["conditioning_view_indices"][0],
                "evaluation_view_indices": [view_index],
                "view_overlap": 0,
                "mean_per_view_psnr": psnr_value,
                "global_pixel_weighted_psnr": psnr_value,
                "mean_ssim": ssim_value,
                "mean_lpips": lpips_value,
                "valid_image_count": int(valid),
                "valid_pixel_count": int(target.numel()) if valid else 0,
                "lpips_count": int(valid),
                "lpips_status": metrics["lpips_status"],
                "PSNR_time": metrics["PSNR_time"] / len(items),
                "SSIM_time": metrics["SSIM_time"] / len(items),
                "LPIPS_time": metrics["LPIPS_time"] / len(items),
                "metric_reduction_time": metrics["metric_reduction_time"] / len(items),
                "checkpoint_hash": hashlib.sha256(
                    (checkpoint_path / "manifest.json").read_bytes()
                ).hexdigest(),
                "contract_hashes": reader.manifest["contract_hashes"],
                "coordinate_chart": "anisotropic_bounding_box_xi",
                "render_time_per_view": render_seconds_per_view,
                "configured_view_microbatch": view_microbatch,
                "used_view_microbatch": used_microbatch,
                "resource_plan": resource_plan,
            }
            write_evaluation_output(
                output_root,
                uid=uid,
                manifold=label,
                metrics=report,
                per_view_table=table[local_index : local_index + 1],
                render_manifest={
                    "view_index": view_index,
                    "target_path": str(target_path),
                    "render_shape": [1, 3, 64, 64],
                    "state_updates": 0,
                    "view_microbatch": used_microbatch,
                },
            )
            reports[label] = report
    peak_memory = (
        int(torch.cuda.max_memory_allocated(device_value))
        if device_value.type == "cuda"
        else 0
    )
    for report in reports.values():
        report["peak_evaluation_memory_bytes"] = peak_memory
    return reports


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-root", default="evaluation")
    parser.add_argument(
        "--alexnet-parameters",
        default="/mnt/sda/hf/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
    )
    parser.add_argument(
        "--lpips-parameters",
        default="/mnt/sda/hf/miniconda3/envs/mvsplat/lib/python3.10/site-packages/lpips/weights/v0.1/alex.pth",
    )
    parser.add_argument("--permit-partial-metrics", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--config")
    parser.add_argument("--view-microbatch", type=int)
    parser.add_argument("--disable-memory-autotune", action="store_true")
    parser.add_argument("--report")
    parser.add_argument("--protocol6-refactor-transaction")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    authorize_runtime(
        root,
        args.protocol6_refactor_transaction,
        purpose="evaluation entrypoint",
        production=True,
    )
    plan = None
    view_microbatch = args.view_microbatch or 1
    if args.config is not None:
        configuration = load_protocol5_config(args.config)
        if args.disable_memory_autotune:
            configuration = replace(configuration, auto_tune_memory=False)
        tuned, plan_value = plan_resources(
            configuration,
            torch.device(args.device),
        )
        plan = plan_value.to_dict()
        view_microbatch = args.view_microbatch or tuned.view_microbatch
    reports = evaluate_checkpoint(
        args.checkpoint,
        output_root=args.output_root,
        alexnet_parameters=args.alexnet_parameters,
        lpips_parameters=args.lpips_parameters,
        device=args.device,
        permit_partial_metrics=args.permit_partial_metrics,
        view_microbatch=view_microbatch,
        resource_plan=plan,
    )
    if args.report is not None:
        atomic_write_json(args.report, reports)
    print(json.dumps(reports, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
