"""Evaluation cameras independent from conditioning cameras."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class EvaluationManifold:
    name: str
    view_indices: torch.Tensor
    extrinsics: torch.Tensor
    intrinsics: torch.Tensor
    validity_mask: torch.Tensor

    def validate(self) -> None:
        if self.name not in {"eval_70", "eval_90"}:
            raise ValueError("evaluation manifold must be eval_70 or eval_90")
        count = self.view_indices.numel()
        if self.view_indices.dtype != torch.int64 or self.view_indices.ndim != 1:
            raise TypeError("evaluation view indices must be one-dimensional INT64")
        if self.extrinsics.shape != (count, 4, 4):
            raise ValueError("evaluation extrinsics must have shape [V,4,4]")
        if self.intrinsics.shape != (count, 3, 3):
            raise ValueError("evaluation intrinsics must have shape [V,3,3]")
        if self.validity_mask.shape != (count,) or self.validity_mask.dtype != torch.bool:
            raise ValueError("evaluation validity mask must be boolean [V]")
        if torch.unique(self.view_indices).numel() != count:
            raise ValueError("evaluation view indices must be unique")


def exact_camera_overlap(
    conditioning_extrinsics: torch.Tensor,
    evaluation_extrinsics: torch.Tensor,
) -> int:
    left = conditioning_extrinsics.reshape(conditioning_extrinsics.shape[0], -1)
    right = evaluation_extrinsics.reshape(evaluation_extrinsics.shape[0], -1)
    return int(torch.all(left[:, None] == right[None], dim=-1).sum())


def validate_independent_manifold(
    conditioning_extrinsics: torch.Tensor,
    manifold: EvaluationManifold,
    *,
    allow_overlap: bool = False,
) -> int:
    manifold.validate()
    overlap = exact_camera_overlap(conditioning_extrinsics, manifold.extrinsics)
    if overlap and not allow_overlap:
        raise ValueError("conditioning and evaluation camera manifolds overlap")
    return overlap
