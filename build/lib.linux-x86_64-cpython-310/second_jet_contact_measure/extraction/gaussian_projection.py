"""Deterministic curvature-aligned Gaussian projection."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .coordinate_retrofit import (
    normalized_to_raw_covariances,
    normalized_to_raw_points,
)


@dataclass(frozen=True)
class GaussianProjection:
    means_normalized: torch.Tensor
    covariance_normalized: torch.Tensor
    means_raw: torch.Tensor
    covariance_raw: torch.Tensor
    colors: torch.Tensor
    opacity: torch.Tensor
    scales: torch.Tensor
    rotations: torch.Tensor


def _metric_frame(
    normals: torch.Tensor,
    curvature: torch.Tensor,
    metric: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    count = normals.shape[0]
    if metric.shape == (3, 3):
        metric = metric[None].expand(count, 3, 3)
    seeds = torch.eye(3, device=normals.device, dtype=normals.dtype)
    frames = []
    curvatures = []
    for index in range(count):
        normal = normals[index]
        current_metric = metric[index]
        scores = torch.abs(seeds @ (current_metric @ normal))
        seed = seeds[torch.argmin(scores)]
        tangent_one = seed - normal * (seed @ current_metric @ normal)
        tangent_one = tangent_one / torch.sqrt(
            torch.clamp(tangent_one @ current_metric @ tangent_one, min=1.0e-12)
        )
        tangent_two = torch.linalg.cross(normal, tangent_one)
        tangent_two = tangent_two / torch.sqrt(
            torch.clamp(tangent_two @ current_metric @ tangent_two, min=1.0e-12)
        )
        tangent = torch.stack((tangent_one, tangent_two), dim=1)
        reduced = tangent.transpose(0, 1) @ current_metric @ curvature[index] @ tangent
        eigenvalues, eigenvectors = torch.linalg.eigh(0.5 * (reduced + reduced.transpose(0, 1)))
        ordered_tangent = tangent @ eigenvectors
        frames.append(torch.cat((ordered_tangent, normal[:, None]), dim=1))
        curvatures.append(eigenvalues)
    return torch.stack(frames), torch.stack(curvatures)


def project_gaussians(
    means: torch.Tensor,
    normals: torch.Tensor,
    curvature: torch.Tensor,
    appearance: torch.Tensor,
    integrated_mass: torch.Tensor,
    metric: torch.Tensor,
    raw_affine: torch.Tensor,
    raw_offset: torch.Tensor,
    *,
    cell_scale: float,
    tangent_scale: float,
    curvature_scale: float,
    normal_scale: float,
    minimum_scale: float,
    maximum_scale: float,
) -> GaussianProjection:
    if means.shape[-1] != 3 or normals.shape != means.shape:
        raise ValueError("Gaussian means and normals must have shape [M,3]")
    if curvature.shape != (means.shape[0], 3, 3):
        raise ValueError("Gaussian curvature must have shape [M,3,3]")
    if not 0 < minimum_scale <= maximum_scale:
        raise ValueError("Gaussian scale bounds are invalid")
    frame, principal_curvature = _metric_frame(normals, curvature, metric)
    tangent = tangent_scale * cell_scale / (
        1 + curvature_scale * principal_curvature.abs() * cell_scale
    )
    normal_values = torch.full(
        (means.shape[0], 1),
        normal_scale * cell_scale,
        device=means.device,
        dtype=means.dtype,
    )
    scales = torch.cat((tangent, normal_values), dim=1).clamp(
        minimum_scale,
        maximum_scale,
    )
    covariance = frame @ torch.diag_embed(scales.square()) @ frame.transpose(-1, -2)
    covariance = 0.5 * (covariance + covariance.transpose(-1, -2))
    eigenvalues = torch.linalg.eigvalsh(covariance)
    if not bool(torch.all(eigenvalues > 0)):
        raise FloatingPointError("Gaussian covariance is not positive definite")
    means_raw = normalized_to_raw_points(means, raw_affine, raw_offset)
    covariance_raw = normalized_to_raw_covariances(covariance, raw_affine)
    colors = appearance[:, :3].clamp(0, 1)
    opacity = (1 - torch.exp(-integrated_mass)).clamp(0, 1)[:, None]
    return GaussianProjection(
        means.float().contiguous(),
        covariance.float().contiguous(),
        means_raw.float().contiguous(),
        covariance_raw.float().contiguous(),
        colors.float().contiguous(),
        opacity.float().contiguous(),
        scales.float().contiguous(),
        frame.float().contiguous(),
    )
