"""BF16 stored cores paired with authoritative FP32 master cores."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..errors import TensorLayoutError
from .layout import TensorRingLayout


@dataclass(frozen=True)
class TensorRingState:
    """Initial continuous contact-measure tensor-ring state."""

    layout: TensorRingLayout
    gx_storage: torch.Tensor
    gn_storage: torch.Tensor
    gb_storage: torch.Tensor
    ga_storage: torch.Tensor
    gx_master: torch.Tensor
    gn_master: torch.Tensor
    gb_master: torch.Tensor
    ga_master: torch.Tensor

    def validate(self) -> None:
        self.layout.validate()
        expected = self.layout.core_shapes
        storage = {
            "Gx": self.gx_storage,
            "Gn": self.gn_storage,
            "GB": self.gb_storage,
            "Ga": self.ga_storage,
        }
        master = {
            "Gx": self.gx_master,
            "Gn": self.gn_master,
            "GB": self.gb_master,
            "Ga": self.ga_master,
        }
        devices = {tensor.device for tensor in (*storage.values(), *master.values())}
        if len(devices) != 1:
            raise TensorLayoutError("all tensor-ring cores must share one explicit device")
        masks = self.layout.padded_masks(next(iter(devices)))
        for name in expected:
            if storage[name].shape != expected[name] or storage[name].dtype != torch.bfloat16:
                raise TensorLayoutError(
                    f"tensor={name} storage; observed shape={tuple(storage[name].shape)}, "
                    f"dtype={storage[name].dtype}; required {expected[name]} BF16"
                )
            if master[name].shape != expected[name] or master[name].dtype != torch.float32:
                raise TensorLayoutError(
                    f"tensor={name} master; observed shape={tuple(master[name].shape)}, "
                    f"dtype={master[name].dtype}; required {expected[name]} FP32"
                )
            if not storage[name].is_contiguous() or not master[name].is_contiguous():
                raise TensorLayoutError(f"tensor={name}; required contiguous physical layout")
            if torch.count_nonzero(storage[name][~masks[name]]) != 0:
                raise TensorLayoutError(f"tensor={name} storage; padded components must be zero")
            if torch.count_nonzero(master[name][~masks[name]]) != 0:
                raise TensorLayoutError(f"tensor={name} master; padded components must be zero")

    @property
    def storage_cores(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.gx_storage,
            self.gn_storage,
            self.gb_storage,
            self.ga_storage,
        )

    @property
    def master_cores(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            self.gx_master,
            self.gn_master,
            self.gb_master,
            self.ga_master,
        )
