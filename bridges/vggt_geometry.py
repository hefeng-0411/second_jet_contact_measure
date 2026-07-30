"""Offline deterministic bridge to the existing VGGT implementation."""

from __future__ import annotations

import importlib
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as functional

from ..errors import VGGTBridgeError
from ..geometry.camera import NormalizedCameras
from ..geometry.coordinate_chart import CoordinateChart
from ..geometry.rays import RayBundle
from ..profiling.nvtx import profile_range


@dataclass(frozen=True)
class VGGTGeometry:
    """VGGT geometry aligned to dataset cameras and the normalized chart."""

    depth_metric: torch.Tensor
    confidence: torch.Tensor
    points_normalized: torch.Tensor
    ray_consistency: torch.Tensor
    raw_depth: torch.Tensor
    raw_confidence: torch.Tensor
    similarity_scale: torch.Tensor
    similarity_rotation: torch.Tensor
    similarity_translation: torch.Tensor


@dataclass(frozen=True)
class VGGTInspection:
    """Offline import and checkpoint evidence."""

    model_module: str
    checkpoint: Path
    checkpoint_bytes: int
    offline: bool


def _camera_centers_from_world_to_camera(extrinsics: torch.Tensor) -> torch.Tensor:
    rotation = extrinsics[..., :3, :3]
    translation = extrinsics[..., :3, 3]
    return -torch.einsum("...ji,...j->...i", rotation, translation)


def _similarity_alignment(source: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fit deterministic least-squares Sim(3) from corresponding camera centers."""
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise VGGTBridgeError(
            f"field=camera alignment; observed shapes={tuple(source.shape)}/{tuple(target.shape)}; "
            "required invariant=equal [V,3]"
        )
    if source.shape[0] < 3:
        raise VGGTBridgeError(
            f"field=camera alignment; observed views={source.shape[0]}; required invariant=at least 3"
        )
    source_mean = source.mean(dim=0)
    target_mean = target.mean(dim=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / source.shape[0]
    left, singular, right_transpose = torch.linalg.svd(covariance)
    sign = torch.sign(torch.linalg.det(left @ right_transpose))
    correction = torch.eye(3, dtype=source.dtype, device=source.device)
    correction[-1, -1] = sign
    rotation = left @ correction @ right_transpose
    variance = source_centered.square().sum() / source.shape[0]
    if variance <= 1.0e-12:
        raise VGGTBridgeError(
            f"field=camera alignment; observed variance={variance.item()}; "
            "required invariant=nondegenerate camera centers"
        )
    scale = (singular * correction.diag()).sum() / variance
    if not torch.isfinite(scale) or scale <= 0:
        raise VGGTBridgeError(
            f"field=camera alignment; observed scale={scale.item()}; "
            "required invariant=finite positive"
        )
    translation = target_mean - scale * (rotation @ source_mean)
    return scale.contiguous(), rotation.contiguous(), translation.contiguous()


class VGGTGeometryBridge:
    """Load local VGGT parameters and return aligned frozen geometry."""

    def __init__(self, root: Path, checkpoint_snapshot: Path) -> None:
        self.root = root.resolve(strict=True)
        self.checkpoint_snapshot = checkpoint_snapshot.resolve(strict=True)
        checkpoint = self.checkpoint_snapshot / "model.safetensors"
        if not checkpoint.is_file():
            raise VGGTBridgeError(
                f"artifact path={checkpoint!s}; observed=missing; "
                "required invariant=local VGGT model.safetensors"
            )
        self.checkpoint = checkpoint
        self._model: torch.nn.Module | None = None

    def inspect(self) -> VGGTInspection:
        """Import the underlying model module without touching the Gradio entrypoint."""
        root_text = str(self.root)
        if root_text not in sys.path:
            sys.path.insert(0, root_text)
        try:
            module = importlib.import_module("vggt.models.vggt")
        except (ImportError, OSError, RuntimeError) as exc:
            raise VGGTBridgeError(
                f"artifact path={self.root!s}; field=vggt.models.vggt; observed={exc!s}; "
                "required invariant=noninteractive import"
            ) from exc
        if not hasattr(module, "VGGT"):
            raise VGGTBridgeError(
                f"artifact path={self.root!s}; field=VGGT; observed=missing; "
                "required invariant=model class"
            )
        offline = os.environ.get("HF_HUB_OFFLINE") == "1"
        return VGGTInspection(module.__name__, self.checkpoint, self.checkpoint.stat().st_size, offline)

    def load(self, device: torch.device | str) -> torch.nn.Module:
        """Load the cached local checkpoint only, set eval mode, and freeze parameters."""
        inspection = self.inspect()
        module = importlib.import_module(inspection.model_module)
        try:
            model = module.VGGT.from_pretrained(
                str(self.checkpoint_snapshot), local_files_only=True
            )
            model.eval()
            model.requires_grad_(False)
            model.to(torch.device(device))
        except (OSError, RuntimeError, ValueError, TypeError) as exc:
            raise VGGTBridgeError(
                f"artifact path={self.checkpoint_snapshot!s}; observed={exc!s}; "
                "required invariant=offline frozen parameter load"
            ) from exc
        self._model = model
        return model

    @profile_range("P1 VGGT")
    def infer(
        self,
        conditioning_images: torch.Tensor,
        dataset_cameras: NormalizedCameras,
        dataset_rays: RayBundle,
        chart: CoordinateChart,
        *,
        ray_sigma: float,
    ) -> VGGTGeometry:
        """Run frozen VGGT and align its world points to authoritative cameras.

        Input is CUDA BF16 ``[V,4,H,W]``. Rays must match VGGT's 518-square
        output. Output geometry is FP32 on the input CUDA device.
        """
        if conditioning_images.ndim != 4 or conditioning_images.shape[1] != 4:
            raise VGGTBridgeError(
                f"tensor=conditioning_images; observed shape={tuple(conditioning_images.shape)}; "
                "required invariant=[V,4,H,W]"
            )
        if conditioning_images.device.type != "cuda" or conditioning_images.dtype != torch.bfloat16:
            raise VGGTBridgeError(
                f"tensor=conditioning_images; observed device={conditioning_images.device}, "
                f"dtype={conditioning_images.dtype}; required invariant=CUDA BF16"
            )
        model = self._model or self.load(conditioning_images.device)
        images = functional.interpolate(
            conditioning_images[:, :3].float(),
            size=(518, 518),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).clamp_(0.0, 1.0).contiguous()
        torch.use_deterministic_algorithms(True)
        dtype = torch.bfloat16
        try:
            with torch.inference_mode(), torch.autocast(
                device_type="cuda", dtype=dtype
            ):
                prediction = model(images)
            pose_module = importlib.import_module("vggt.utils.pose_enc")
            predicted_extrinsics, _ = pose_module.pose_encoding_to_extri_intri(
                prediction["pose_enc"], images.shape[-2:]
            )
        except (RuntimeError, KeyError, ImportError, ValueError) as exc:
            raise VGGTBridgeError(
                f"field=VGGT inference; observed={exc!s}; "
                "required invariant=deterministic depth, confidence, points, pose"
            ) from exc
        raw_depth = prediction["depth"].squeeze(0).squeeze(-1).float().contiguous()
        raw_confidence = prediction["depth_conf"].squeeze(0).float().contiguous()
        points = prediction["world_points"].squeeze(0).float().contiguous()
        predicted_centers = _camera_centers_from_world_to_camera(
            predicted_extrinsics.squeeze(0).float()
        )
        target_centers = dataset_cameras.camera_to_world_artifact_cv[:, :3, 3].to(
            points.device
        )
        scale, rotation, translation = _similarity_alignment(
            predicted_centers, target_centers
        )
        points_artifact = (
            scale * torch.einsum("ij,vhwj->vhwi", rotation, points)
            + translation
        ).contiguous()
        affine = chart.artifact_to_normalized.to(points.device)
        points_normalized = (
            torch.einsum("ij,vhwj->vhwi", affine[:3, :3], points_artifact)
            + affine[:3, 3]
        ).contiguous()
        directions = dataset_rays.directions
        centers = dataset_rays.centers[:, None, None, :]
        if directions.shape != points_normalized.shape:
            raise VGGTBridgeError(
                f"tensor=dataset rays/points; observed shapes={tuple(directions.shape)}/"
                f"{tuple(points_normalized.shape)}; required invariant=identity"
            )
        displacement = points_normalized - centers
        metric = chart.metric.to(points.device)
        depth_metric = torch.einsum(
            "vhwk,kl,vhwl->vhw", displacement, metric, directions
        ).contiguous()
        ray_points = centers + depth_metric[..., None] * directions
        residual = points_normalized - ray_points
        ray_consistency = torch.sqrt(
            torch.clamp_min(
                torch.einsum("vhwk,kl,vhwl->vhw", residual, metric, residual),
                0.0,
            )
        ).contiguous()
        if not all(
            torch.isfinite(value).all()
            for value in (depth_metric, points_normalized, ray_consistency, raw_confidence)
        ):
            raise VGGTBridgeError(
                "field=VGGT outputs; observed nonfinite; required invariant=finite geometry"
            )
        if (depth_metric <= 0).any():
            raise VGGTBridgeError(
                f"field=metric depth; observed minimum={depth_metric.min().item()}; "
                "required invariant=positive camera-facing geometry"
            )
        if (raw_confidence < 1.0).any():
            raise VGGTBridgeError(
                f"field=depth_conf; observed minimum={raw_confidence.min().item()}; "
                "required invariant=VGGT expp1 confidence >= 1"
            )
        bounded_confidence = (1.0 - raw_confidence.reciprocal()).clamp(0.0, 1.0)
        attenuated = bounded_confidence * torch.exp(
            -ray_consistency.square() / (2.0 * ray_sigma * ray_sigma)
        )
        return VGGTGeometry(
            depth_metric,
            attenuated.contiguous(),
            points_normalized,
            ray_consistency,
            raw_depth,
            raw_confidence,
            scale,
            rotation,
            translation,
        )

    def release(self) -> None:
        """Release model references and cached CUDA allocator blocks."""
        self._model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
