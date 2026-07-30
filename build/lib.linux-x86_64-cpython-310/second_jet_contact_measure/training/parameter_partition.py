"""Exact ownership classes for Protocol 2–3 trainable tensors."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import torch


class OwnershipClass(str, Enum):
    REPLICATED_GLOBAL = "replicated_global"
    SPATIAL_SHARD = "spatial_shard"


@dataclass
class OwnedParameter:
    name: str
    master: torch.Tensor
    ownership: OwnershipClass
    padded_mask: torch.Tensor | None = None

    def validate(self) -> None:
        if not self.name:
            raise ValueError("owned parameter name cannot be empty")
        if self.master.dtype != torch.float32:
            raise TypeError(f"{self.name} master parameter must be FP32")
        if not self.master.is_contiguous():
            raise ValueError(f"{self.name} master parameter must be contiguous")
        if self.padded_mask is not None:
            if self.padded_mask.shape != self.master.shape:
                raise ValueError(f"{self.name} padded mask shape mismatch")
            if self.padded_mask.dtype != torch.bool:
                raise TypeError(f"{self.name} padded mask must be boolean")

    def zero_padded_gradient(self) -> None:
        if self.master.grad is not None and self.padded_mask is not None:
            self.master.grad.masked_fill_(~self.padded_mask, 0)

    def execution_copy(self) -> torch.Tensor:
        return self.master.to(torch.bfloat16)


@dataclass(frozen=True)
class ParameterPartition:
    replicated: tuple[OwnedParameter]
    spatial: tuple[OwnedParameter]

    @classmethod
    def classify(cls, parameters: list[OwnedParameter]) -> "ParameterPartition":
        names: set[str] = set()
        replicated: list[OwnedParameter] = []
        spatial: list[OwnedParameter] = []
        for item in parameters:
            item.validate()
            if item.name in names:
                raise ValueError(f"duplicate parameter name {item.name}")
            names.add(item.name)
            if item.ownership is OwnershipClass.REPLICATED_GLOBAL:
                replicated.append(item)
            else:
                spatial.append(item)
        return cls(tuple(replicated), tuple(spatial))

    @property
    def all(self) -> tuple[OwnedParameter]:
        return self.replicated + self.spatial

    def zero_padded_gradients(self) -> None:
        for item in self.all:
            item.zero_padded_gradient()

    def assert_padded_gradients_zero(self) -> None:
        for item in self.all:
            if item.master.grad is not None and item.padded_mask is not None:
                if torch.count_nonzero(item.master.grad[~item.padded_mask]):
                    raise FloatingPointError(f"{item.name} padded gradient is nonzero")
