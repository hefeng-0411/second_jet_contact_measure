"""TRELLIS render transforms, artifact affine, and pixel intrinsics."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ..errors import ArtifactSchemaError, CameraConventionError, IntrinsicResolutionError


@dataclass(frozen=True)
class TransformBank:
    """Authoritative Blender camera-to-world frames in artifact coordinates."""

    camera_to_world_opengl: torch.Tensor
    camera_to_world_cv: torch.Tensor
    intrinsics: torch.Tensor
    artifact_affine: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    frame_paths: tuple[str, ...]
    image_size: tuple[int, int]
    camera_validity_mask: torch.Tensor
    artifact_affine_valid: bool


def _artifact_affine(scale: object, offset: object, path: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    scale_tensor = torch.as_tensor(scale, dtype=torch.float32)
    if scale_tensor.ndim == 0:
        scale_vector = scale_tensor.repeat(3)
    elif scale_tensor.shape == (3,):
        scale_vector = scale_tensor
    else:
        raise ArtifactSchemaError(
            f"artifact path={path!s}; field=scale; observed shape={tuple(scale_tensor.shape)}; "
            "required invariant=positive scalar or [3]"
        )
    offset_tensor = torch.as_tensor(offset, dtype=torch.float32)
    if offset_tensor.shape != (3,) or not torch.isfinite(offset_tensor).all():
        raise ArtifactSchemaError(
            f"artifact path={path!s}; field=offset; observed={offset!r}; "
            "required invariant=finite [3]"
        )
    if not torch.isfinite(scale_vector).all() or (scale_vector <= 0).any():
        raise ArtifactSchemaError(
            f"artifact path={path!s}; field=scale; observed={scale_vector.tolist()}; "
            "required invariant=finite positive"
        )
    affine = torch.eye(4, dtype=torch.float32)
    affine[:3, :3] = torch.diag(scale_vector)
    affine[:3, 3] = offset_tensor
    return affine.contiguous(), scale_vector.contiguous(), offset_tensor.contiguous()


def intrinsics_from_horizontal_fov(
    fov_x: float, width: int, height: int, pixel_aspect_ratio: float = 1.0
) -> torch.Tensor:
    """Create a pixel-space intrinsic matrix from Blender's horizontal FOV.

    The verified renderer uses square pixels and centered principal point. The
    returned tensor is FP32 CPU ``[3,3]``.
    """
    if not 0.0 < fov_x < torch.pi:
        raise IntrinsicResolutionError(
            f"field=camera_angle_x; observed={fov_x}; required invariant=0 < fov < pi"
        )
    if width <= 0 or height <= 0 or pixel_aspect_ratio <= 0:
        raise IntrinsicResolutionError(
            f"field=image geometry; observed={(width, height, pixel_aspect_ratio)}; "
            "required invariant=positive dimensions and pixel aspect"
        )
    fx = width / (2.0 * torch.tan(torch.tensor(fov_x / 2.0))).item()
    fy = fx / pixel_aspect_ratio
    return torch.tensor(
        [[fx, 0.0, width / 2.0], [0.0, fy, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
    ).contiguous()


def parse_transform_bank(
    path: Path,
    image_size: tuple[int, int],
    rotation_tolerance: float = 1.0e-5,
    homogeneous_tolerance: float = 1.0e-7,
) -> TransformBank:
    """Parse Blender OpenGL camera-to-world frames and convert axes to CV rays."""
    try:
        decoded = json.loads(path.read_text(encoding="utf-8"))
        frames = decoded["frames"]
        matrices = torch.tensor(
            [frame["transform_matrix"] for frame in frames], dtype=torch.float32
        )
        fovs = [float(frame["camera_angle_x"]) for frame in frames]
        frame_paths = tuple(str(frame["file_path"]) for frame in frames)
        affine, scale, offset = _artifact_affine(decoded["scale"], decoded["offset"], path)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise ArtifactSchemaError(
            f"artifact path={path!s}; observed={exc!s}; "
            "required invariant=TRELLIS transform schema"
        ) from exc
    if matrices.ndim != 3 or matrices.shape[1:] != (4, 4):
        raise CameraConventionError(
            f"artifact path={path!s}; observed shape={tuple(matrices.shape)}; "
            "required invariant=[V,4,4] camera-to-world"
        )
    bottom_error = torch.max(
        torch.abs(matrices[:, 3] - torch.tensor([0.0, 0.0, 0.0, 1.0]))
    ).item()
    rotations = matrices[:, :3, :3]
    orthogonal_error = torch.linalg.matrix_norm(
        rotations.transpose(1, 2) @ rotations
        - torch.eye(3, dtype=torch.float32).expand(rotations.shape[0], 3, 3)
    ).max().item()
    determinants = torch.linalg.det(rotations)
    if bottom_error > homogeneous_tolerance or orthogonal_error > rotation_tolerance:
        raise CameraConventionError(
            f"artifact path={path!s}; field=transform_matrix; "
            f"observed homogeneous residual={bottom_error}, rotation residual={orthogonal_error}; "
            f"required invariant=residuals <= {homogeneous_tolerance}/{rotation_tolerance}"
        )
    if (determinants <= 0).any():
        raise CameraConventionError(
            f"artifact path={path!s}; field=rotation determinant; "
            f"observed minimum={determinants.min().item()}; required invariant=positive"
        )
    width, height = image_size
    intrinsics = torch.stack(
        [intrinsics_from_horizontal_fov(fov, width, height) for fov in fovs]
    ).contiguous()
    cv = matrices.clone()
    cv[:, :3, 1:3] *= -1.0
    return TransformBank(
        matrices.contiguous(),
        cv.contiguous(),
        intrinsics,
        affine,
        scale,
        offset,
        frame_paths,
        image_size,
        torch.ones(matrices.shape[0], dtype=torch.bool),
        True,
    )


def identity_transform_bank(
    expected_frames: int, image_size: tuple[int, int]
) -> TransformBank:
    """Return fixed-capacity identity cameras protected by false validity masks."""
    cameras = torch.eye(4, dtype=torch.float32).expand(
        expected_frames, 4, 4
    ).clone().contiguous()
    intrinsics = torch.eye(3, dtype=torch.float32).expand(
        expected_frames, 3, 3
    ).clone().contiguous()
    return TransformBank(
        cameras,
        cameras.clone(),
        intrinsics,
        torch.eye(4, dtype=torch.float32),
        torch.ones(3, dtype=torch.float32),
        torch.zeros(3, dtype=torch.float32),
        tuple("" for _ in range(expected_frames)),
        image_size,
        torch.zeros(expected_frames, dtype=torch.bool),
        False,
    )


def parse_transform_bank_tolerant(
    path: Path,
    image_size: tuple[int, int],
    expected_frames: int,
    rotation_tolerance: float = 1.0e-5,
    homogeneous_tolerance: float = 1.0e-7,
) -> TransformBank:
    """Parse independent camera slots and retain identities for missing JSON/frames."""
    fallback = identity_transform_bank(expected_frames, image_size)
    if not path.is_file():
        return fallback
    try:
        decoded = json.loads(path.read_text(encoding="utf-8"))
        frames = decoded["frames"]
        if not isinstance(frames, list):
            return fallback
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return fallback
    try:
        affine, scale, offset = _artifact_affine(
            decoded["scale"], decoded["offset"], path
        )
        affine_valid = True
    except (ArtifactSchemaError, KeyError, TypeError, ValueError):
        affine = fallback.artifact_affine
        scale = fallback.scale
        offset = fallback.offset
        affine_valid = False
    opengl = fallback.camera_to_world_opengl.clone()
    cv = fallback.camera_to_world_cv.clone()
    intrinsics = fallback.intrinsics.clone()
    validity = fallback.camera_validity_mask.clone()
    frame_paths = ["" for _ in range(expected_frames)]
    width, height = image_size
    identity3 = torch.eye(3, dtype=torch.float32)
    expected_bottom = torch.tensor([0.0, 0.0, 0.0, 1.0])
    for frame in frames:
        try:
            frame_path = str(frame["file_path"])
            stem = Path(frame_path).stem
            if not stem.isdecimal():
                continue
            slot = int(stem)
            if slot < 0 or slot >= expected_frames or validity[slot]:
                continue
            matrix = torch.tensor(frame["transform_matrix"], dtype=torch.float32)
            if matrix.shape != (4, 4) or not torch.isfinite(matrix).all():
                continue
            rotation = matrix[:3, :3]
            bottom_error = torch.max(torch.abs(matrix[3] - expected_bottom)).item()
            rotation_error = torch.linalg.matrix_norm(
                rotation.T @ rotation - identity3
            ).item()
            determinant = torch.linalg.det(rotation).item()
            if (
                bottom_error > homogeneous_tolerance
                or rotation_error > rotation_tolerance
                or determinant <= 0.0
            ):
                continue
            intrinsic = intrinsics_from_horizontal_fov(
                float(frame["camera_angle_x"]), width, height
            )
        except (
            KeyError,
            TypeError,
            ValueError,
            IntrinsicResolutionError,
            RuntimeError,
        ):
            continue
        opengl[slot] = matrix
        converted = matrix.clone()
        converted[:3, 1:3] *= -1.0
        cv[slot] = converted
        intrinsics[slot] = intrinsic
        frame_paths[slot] = frame_path
        validity[slot] = True
    return TransformBank(
        opengl.contiguous(),
        cv.contiguous(),
        intrinsics.contiguous(),
        affine.contiguous(),
        scale.contiguous(),
        offset.contiguous(),
        tuple(frame_paths),
        image_size,
        validity.contiguous(),
        affine_valid,
    )
