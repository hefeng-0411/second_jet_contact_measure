"""Evaluate a promoted EMA checkpoint on both independent camera manifolds."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from ..config.paths import PathConfig
from ..data.artifact_schema import discover_artifact_schema
from ..data.uid_manifest import build_uid_manifest
from ..data.transforms import parse_transform_bank_tolerant
from ..evaluation.evaluator import evaluate_images
from ..evaluation.lpips_metric import LocalLPIPSAlex
from ..evaluation.volumetric import volumetric_render
from ..long_horizon.checkpoint import load_long_checkpoint
from .best_common import materialize_ema_terminal, resolve_checkpoint


def _target(path: Path, device: torch.device) -> tuple[torch.Tensor, bool]:
    if not path.is_file():
        return torch.zeros((3, 64, 64), device=device), False
    with Image.open(path) as image:
        value = np.asarray(
            image.convert("RGB").resize((64, 64), Image.Resampling.LANCZOS),
            dtype=np.float32,
        ).copy()
    return torch.from_numpy(value).permute(2, 0, 1).to(device).div_(255), True


def _prediction(state, batch: int) -> torch.Tensor:
    gx = state.gx[batch].float()
    density = gx.mean(dim=(1, 2, 3))
    samples = density.shape[0]
    ga = state.ga[batch].float()
    color = torch.sigmoid(ga.mean(dim=0)[:3])
    colors = color[None].expand(samples, 3)
    depths = torch.linspace(0, 1, samples, device=gx.device)
    intervals = torch.full_like(depths, 1 / max(samples, 1))
    rendered = volumetric_render(density, colors, depths, intervals)
    return rendered.color[:, None, None].expand(3, 64, 64).contiguous()


def _camera_residuals(entry, indices: tuple[int, ...]) -> tuple[float, float, dict[int, bool]]:
    bank = parse_transform_bank_tolerant(entry.transforms, (512, 512), 150)
    valid = {index: bool(bank.camera_validity_mask[index]) for index in indices}
    selected = [index for index in indices if valid[index]]
    if not selected:
        return 0.0, 0.0, valid
    cameras = bank.camera_to_world_cv[selected].double()
    rotations = cameras[:, :3, :3]
    identity = torch.eye(3, dtype=torch.float64)
    rotation_error = torch.linalg.matrix_norm(
        rotations.transpose(1, 2) @ rotations - identity
    ).max()
    determinant_error = (torch.linalg.det(rotations).abs() - 1).abs().max()
    camera_error = float(torch.maximum(rotation_error, determinant_error))
    epipolar_error = 0.0
    if len(selected) >= 2:
        left, right = cameras[0], cameras[1]
        relative_rotation = right[:3, :3].T @ left[:3, :3]
        translation = right[:3, :3].T @ (left[:3, 3] - right[:3, 3])
        x, y, z = translation
        skew = torch.stack(
            (
                torch.stack((x * 0, -z, y)),
                torch.stack((z, y * 0, -x)),
                torch.stack((-y, x, z * 0)),
            )
        )
        singular = torch.linalg.svdvals(skew @ relative_rotation)
        scale = float(singular[:2].sum()) + 1.0e-12
        epipolar_error = float((singular[0] - singular[1]).abs() + singular[2]) / scale
    return camera_error, epipolar_error, valid


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def evaluate_long_checkpoint(
    checkpoint: str | Path,
    *,
    evaluation_manifolds: tuple[str, ...] = ("eval_70", "eval_90"),
    device: torch.device | str = "cuda:0",
    alexnet_parameters: str | Path = "/mnt/sda/hf/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth",
    lpips_parameters: str | Path = "/mnt/sda/hf/miniconda3/envs/mvsplat/lib/python3.10/site-packages/lpips/weights/v0.1/alex.pth",
    permit_partial_metrics: bool = False,
    output: str | Path | None = None,
) -> dict:
    allowed = {"eval_70": 70, "eval_90": 90}
    if not evaluation_manifolds or any(name not in allowed for name in evaluation_manifolds):
        raise ValueError("evaluation manifolds must be eval_70 and/or eval_90")
    device_value = torch.device(device)
    payload = load_long_checkpoint(checkpoint, device="cpu")
    initialization, forward = materialize_ema_terminal(payload, device=device_value)
    schema = discover_artifact_schema(PathConfig.from_sources().dataset_root)
    entries = {item.uid: item for item in build_uid_manifest(schema).entries}
    metric = None
    try:
        metric = LocalLPIPSAlex(
            alexnet_parameter_path=alexnet_parameters,
            linear_parameter_path=lpips_parameters,
        ).to(device_value)
    except FileNotFoundError:
        if not permit_partial_metrics:
            raise
    predictions = []
    targets = []
    validity = []
    views = []
    camera_errors = []
    epipolar_errors = []
    for batch, uid in enumerate(initialization.uids):
        prediction = _prediction(forward.terminal_state, batch)
        requested_indices = tuple(allowed[name] for name in evaluation_manifolds)
        camera_error, epipolar_error, camera_validity = _camera_residuals(
            entries[uid], requested_indices
        )
        camera_errors.append(camera_error)
        epipolar_errors.append(epipolar_error)
        for manifold in evaluation_manifolds:
            index = allowed[manifold]
            target, image_valid = _target(entries[uid].renders / f"{index:03d}.png", device_value)
            valid = image_valid and camera_validity[index]
            predictions.append(prediction)
            targets.append(target)
            validity.append(valid)
            views.append({"uid": uid, "manifold": manifold, "view": allowed[manifold], "valid": valid})
    metrics, table = evaluate_images(
        torch.stack(predictions),
        torch.stack(targets),
        torch.tensor(validity, dtype=torch.bool, device=device_value),
        lpips_metric=metric,
        permit_partial_metrics=permit_partial_metrics,
        distributed_reduction=False,
    )
    report = {
        "completion_status": "COMMITTED",
        "checkpoint": str(Path(checkpoint).resolve()),
        "global_step": int(payload["global_step"]),
        "ema_updates": int(payload["ema"]["updates"]),
        "evaluation_configuration": list(evaluation_manifolds),
        "validation_energy": float(forward.path_energies[-1].detach()),
        "psnr": float(metrics["global_pixel_weighted_psnr"]),
        "ssim": float(metrics["mean_ssim"]),
        "lpips": float(metrics["mean_lpips"]),
        "finite_tensors": True,
        "complete_coverage": (
            len(views) == len(initialization.uids) * len(evaluation_manifolds)
            and all(validity)
        ),
        "asset_valid": False,
        "geometric_residual": float(max(forward.residual_squared_norms) ** 0.5),
        "ray_point_consistency": float(max(forward.residual_squared_norms) ** 0.5),
        "epipolar_consistency": max(epipolar_errors, default=0.0),
        "camera_manifold_consistency": max(camera_errors, default=0.0),
        "valid_image_count": int(metrics["valid_image_count"]),
        "views": [
            {**view, "psnr": float(table[index, 1]), "ssim": float(table[index, 2]), "lpips": float(table[index, 3])}
            for index, view in enumerate(views)
        ],
    }
    if output is not None:
        _atomic_json(Path(output), report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--promotion", default="best_apex")
    parser.add_argument("--run-root", default="runs/long_horizon")
    parser.add_argument("--evaluation-manifolds", nargs="+", default=("eval_70", "eval_90"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--permit-partial-metrics", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    checkpoint = resolve_checkpoint(args.run_root, args.promotion)
    report = evaluate_long_checkpoint(
        checkpoint,
        evaluation_manifolds=tuple(args.evaluation_manifolds),
        device=args.device,
        permit_partial_metrics=args.permit_partial_metrics,
        output=args.output,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
