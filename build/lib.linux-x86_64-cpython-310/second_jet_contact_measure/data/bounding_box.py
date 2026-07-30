"""Strict anisotropic bounding-box chart construction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch

from ..errors import BoundingBoxError


@dataclass(frozen=True)
class BoundingBox:
    """FP32 affine chart mapping artifact coordinates to ``[-1,1]^3``."""

    minimum: torch.Tensor
    maximum: torch.Tensor
    center: torch.Tensor
    half_extent: torch.Tensor
    box_to_normalized: torch.Tensor
    metric: torch.Tensor
    metric_inverse: torch.Tensor
    volume_jacobian: torch.Tensor
    valid: bool

    def normalize(self, points: torch.Tensor) -> torch.Tensor:
        """Map FP32 points ``[...,3]`` into the normalized chart."""
        if points.shape[-1] != 3 or not points.dtype.is_floating_point:
            raise BoundingBoxError(
                f"field=points; observed shape={tuple(points.shape)}, dtype={points.dtype}; "
                "required invariant=floating [...,3]"
            )
        return ((points - self.center.to(points.device)) / self.half_extent.to(points.device)).contiguous()

    def denormalize(self, coordinates: torch.Tensor) -> torch.Tensor:
        """Map normalized coordinates ``[...,3]`` back to artifact coordinates."""
        if coordinates.shape[-1] != 3 or not coordinates.dtype.is_floating_point:
            raise BoundingBoxError(
                f"field=coordinates; observed shape={tuple(coordinates.shape)}; "
                "required invariant=floating [...,3]"
            )
        return (
            self.center.to(coordinates.device)
            + self.half_extent.to(coordinates.device) * coordinates
        ).contiguous()


def parse_bounding_box(path: Path, tolerance: float = 1.0e-5) -> BoundingBox:
    """Parse the verified ``min/max/width/height/length`` scalar schema."""
    try:
        decoded = json.loads(path.read_text(encoding="utf-8"))
        minimum = torch.tensor(decoded["min"], dtype=torch.float32)
        maximum = torch.tensor(decoded["max"], dtype=torch.float32)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise BoundingBoxError(
            f"artifact path={path!s}; observed={exc!s}; "
            "required invariant=numeric min and max vectors"
        ) from exc
    if minimum.shape != (3,) or maximum.shape != (3,):
        raise BoundingBoxError(
            f"artifact path={path!s}; observed min/max shapes={minimum.shape}/{maximum.shape}; "
            "required invariant=[3]"
        )
    extent = maximum - minimum
    if not torch.isfinite(extent).all() or (extent <= 0).any():
        raise BoundingBoxError(
            f"artifact path={path!s}; observed extent={extent.tolist()}; "
            "required invariant=finite strictly positive extents"
        )
    scalar_extent = torch.tensor(
        [decoded.get("width"), decoded.get("height"), decoded.get("length")],
        dtype=torch.float32,
    )
    residual = torch.max(torch.abs(scalar_extent - extent)).item()
    if not torch.isfinite(scalar_extent).all() or residual > tolerance:
        raise BoundingBoxError(
            f"artifact path={path!s}; field=width,height,length; "
            f"observed={scalar_extent.tolist()}, extent={extent.tolist()}, residual={residual}; "
            f"required invariant=residual <= {tolerance}"
        )
    center = 0.5 * (minimum + maximum)
    half = 0.5 * extent
    inverse_half = torch.diag(1.0 / half)
    homogeneous = torch.eye(4, dtype=torch.float32)
    homogeneous[:3, :3] = inverse_half
    homogeneous[:3, 3] = -(inverse_half @ center)
    metric = torch.diag(half.square())
    metric_inverse = torch.diag(half.reciprocal().square())
    volume = half.prod().abs()
    return BoundingBox(
        minimum.contiguous(),
        maximum.contiguous(),
        center.contiguous(),
        half.contiguous(),
        homogeneous.contiguous(),
        metric.contiguous(),
        metric_inverse.contiguous(),
        volume.contiguous(),
        True,
    )


def identity_bounding_box() -> BoundingBox:
    """Return an identity ``xi`` chart used only behind a false validity mask."""
    minimum = -torch.ones(3, dtype=torch.float32)
    maximum = torch.ones(3, dtype=torch.float32)
    center = torch.zeros(3, dtype=torch.float32)
    half = torch.ones(3, dtype=torch.float32)
    identity = torch.eye(4, dtype=torch.float32)
    metric = torch.eye(3, dtype=torch.float32)
    return BoundingBox(
        minimum,
        maximum,
        center,
        half,
        identity,
        metric,
        metric.clone(),
        torch.tensor(1.0, dtype=torch.float32),
        False,
    )


def parse_bounding_box_tolerant(path: Path) -> BoundingBox:
    """Parse a box or return an identity chart marked invalid when JSON is absent."""
    if not path.is_file():
        return identity_bounding_box()
    try:
        return parse_bounding_box(path)
    except (BoundingBoxError, OSError, TypeError, ValueError, KeyError):
        return identity_bounding_box()
