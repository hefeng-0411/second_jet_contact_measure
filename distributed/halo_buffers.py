"""Preallocated contiguous buffers for staged width-two halo communication."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class AxisBuffers:
    send_minus: torch.Tensor
    send_plus: torch.Tensor
    recv_minus: torch.Tensor
    recv_plus: torch.Tensor


@dataclass
class HaloBuffers:
    x: AxisBuffers
    y: AxisBuffers
    z: AxisBuffers
    extended_x: torch.Tensor
    extended_y: torch.Tensor
    extended_z: torch.Tensor
    width: int = 2

    @classmethod
    def allocate(
        cls,
        local_shape: tuple[int, int, int, int, int],
        *,
        device: torch.device | str,
        dtype: torch.dtype,
        width: int = 2,
    ) -> "HaloBuffers":
        if width != 2:
            raise ValueError("Protocol 4 requires halo width two")
        batch, nz, ny, nx, rank = local_shape

        def axis(shape: tuple[int, ...]) -> AxisBuffers:
            tensors = tuple(
                torch.empty(shape, device=device, dtype=dtype).contiguous()
                for _ in range(4)
            )
            return AxisBuffers(*tensors)

        x = axis((batch, nz, ny, width, rank))
        y = axis((batch, nz, width, nx + 2 * width, rank))
        z = axis((batch, width, ny + 2 * width, nx + 2 * width, rank))
        return cls(
            x=x,
            y=y,
            z=z,
            extended_x=torch.zeros(
                (batch, nz, ny, nx + 2 * width), device=device, dtype=dtype
            ).unsqueeze(-1).expand(-1, -1, -1, -1, rank).clone().contiguous(),
            extended_y=torch.zeros(
                (batch, nz, ny + 2 * width, nx + 2 * width, rank),
                device=device,
                dtype=dtype,
            ).contiguous(),
            extended_z=torch.zeros(
                (batch, nz + 2 * width, ny + 2 * width, nx + 2 * width, rank),
                device=device,
                dtype=dtype,
            ).contiguous(),
            width=width,
        )

    @property
    def communication_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for axis in (self.x, self.y, self.z)
            for tensor in (axis.send_minus, axis.send_plus)
        )

    def validate(self) -> None:
        for axis in (self.x, self.y, self.z):
            for tensor in (
                axis.send_minus,
                axis.send_plus,
                axis.recv_minus,
                axis.recv_plus,
            ):
                if tensor.device.type != "cuda":
                    raise ValueError("halo communication buffers must reside on CUDA")
                if not tensor.is_contiguous() or tensor.storage_offset() != 0:
                    raise ValueError("halo communication buffers must be base-contiguous")
                if tensor.stride(-1) != 1:
                    raise ValueError("innermost rank dimension must be contiguous")


@dataclass
class HaloBufferFamilies:
    """Persistent BF16 and FP32 communication storage for all solver families."""

    primal: HaloBuffers
    residual: HaloBuffers
    newton: HaloBuffers
    hvp: HaloBuffers
    adjoint: HaloBuffers
    preconditioned: HaloBuffers

    @classmethod
    def allocate(
        cls,
        local_shape: tuple[int, int, int, int, int],
        *,
        device: torch.device | str,
    ) -> "HaloBufferFamilies":
        return cls(
            HaloBuffers.allocate(local_shape, device=device, dtype=torch.bfloat16),
            *(
                HaloBuffers.allocate(local_shape, device=device, dtype=torch.float32)
                for _ in range(5)
            ),
        )
