"""Direct padded feature construction at ray-contact samples."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..errors import TensorLayoutError


@dataclass(frozen=True)
class ContactFeatures:
    """BF16 padded contact features and their logical channel count."""

    values: torch.Tensor
    logical_channels: int
    validity_mask: torch.Tensor


def foreground_mask_from_jets(
    image_jets: torch.Tensor, threshold: float = 1.0e-4
) -> torch.Tensor:
    """Derive a deterministic foreground predicate from the RGB value channels."""
    if image_jets.ndim != 2 or image_jets.shape[1] < 3:
        raise TensorLayoutError("image_jets must be [Q,C>=3]")
    if threshold < 0:
        raise ValueError("foreground threshold must be nonnegative")
    return (image_jets[:, :3].float().abs().amax(dim=1) > threshold).contiguous()


def contact_features(
    image_jets: torch.Tensor,
    ray_directions: torch.Tensor,
    contact_depth: torch.Tensor,
    normals: torch.Tensor,
    mean_curvature: torch.Tensor,
    gaussian_curvature: torch.Tensor,
    feature_prior: torch.Tensor,
    structure_prior: torch.Tensor,
    confidence: torch.Tensor,
    *,
    output_dimension: int,
    validity_mask: torch.Tensor | None = None,
) -> ContactFeatures:
    """Construct ``Psi`` by direct contractions and smooth scalar nonlinearities."""
    count = image_jets.shape[0]
    vector_shapes = {
        "ray_directions": ray_directions.shape,
        "normals": normals.shape,
    }
    if image_jets.ndim != 2:
        raise TensorLayoutError("image_jets must be [Q,C]")
    if any(shape != (count, 3) for shape in vector_shapes.values()):
        raise TensorLayoutError(
            f"contact vectors must be {(count, 3)}; observed={vector_shapes}"
        )
    for name, tensor in (
        ("contact_depth", contact_depth),
        ("mean_curvature", mean_curvature),
        ("gaussian_curvature", gaussian_curvature),
        ("confidence", confidence),
    ):
        if tensor.shape != (count,):
            raise TensorLayoutError(
                f"{name} must be {(count,)}; observed={tuple(tensor.shape)}"
            )
    if (
        feature_prior.ndim != 2
        or structure_prior.ndim != 2
        or feature_prior.shape[0] != count
        or structure_prior.shape[0] != count
    ):
        raise TensorLayoutError("anchor priors must be [Q,D]")
    jets = image_jets.float()
    directions = ray_directions.float()
    normal = normals.float()
    h = mean_curvature.float()
    k = gaussian_curvature.float()
    depth = contact_depth.float()
    direction_normal = torch.einsum("qi,qi->q", directions, normal)
    logical = torch.cat(
        (
            jets,
            directions,
            depth[:, None],
            normal,
            h[:, None],
            k[:, None],
            feature_prior.float(),
            structure_prior.float(),
            confidence.float()[:, None],
            direction_normal[:, None],
            torch.tanh(depth)[:, None],
            torch.tanh(h * k)[:, None],
        ),
        dim=1,
    )
    logical_channels = logical.shape[1]
    if output_dimension < logical_channels:
        raise TensorLayoutError(
            f"field=output_dimension; observed={output_dimension}; "
            f"required at least logical channels={logical_channels}"
        )
    result = torch.zeros(
        (count, output_dimension),
        dtype=torch.bfloat16,
        device=image_jets.device,
    )
    valid = torch.isfinite(logical).all(dim=1)
    if validity_mask is not None:
        if validity_mask.shape != (count,):
            raise TensorLayoutError("contact feature validity must be [Q]")
        valid = valid & validity_mask.to(device=valid.device, dtype=torch.bool)
    result[:, :logical_channels] = torch.where(
        valid[:, None], logical, torch.zeros_like(logical)
    ).to(torch.bfloat16)
    return ContactFeatures(result.contiguous(), logical_channels, valid.contiguous())
