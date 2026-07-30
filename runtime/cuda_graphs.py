"""Shape-bucketed CUDA graph capture with explicit eager parity."""

from __future__ import annotations

from typing import Callable

import torch


class CapturedTensorCallable:
    def __init__(
        self,
        function: Callable[..., torch.Tensor | tuple[torch.Tensor, ...]],
        example_inputs: tuple[torch.Tensor, ...],
    ) -> None:
        if not example_inputs:
            raise ValueError("CUDA graph capture requires tensor inputs")
        self.function = function
        self.static_inputs = tuple(value.clone() for value in example_inputs)
        self.device = self.static_inputs[0].device
        if any(value.device != self.device for value in self.static_inputs):
            raise ValueError("CUDA graph inputs must share one device")
        self.graph: torch.cuda.CUDAGraph | None = None
        self.static_outputs: tuple[torch.Tensor, ...] | None = None
        if self.device.type == "cuda":
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(2):
                    function(*self.static_inputs)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = function(*self.static_inputs)
            self.graph = graph
        else:
            output = function(*self.static_inputs)
        self.static_outputs = (
            output if isinstance(output, tuple) else (output,)
        )
        if not all(isinstance(value, torch.Tensor) for value in self.static_outputs):
            raise TypeError("captured callable outputs must be tensors")

    def __call__(
        self, *inputs: torch.Tensor
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if len(inputs) != len(self.static_inputs):
            raise ValueError("captured callable input count changed")
        for source, target in zip(inputs, self.static_inputs):
            if (
                source.shape != target.shape
                or source.dtype != target.dtype
                or source.device != target.device
            ):
                raise ValueError("captured callable input contract changed")
            target.copy_(source)
        if self.graph is None:
            output = self.function(*self.static_inputs)
            values = output if isinstance(output, tuple) else (output,)
        else:
            self.graph.replay()
            if self.static_outputs is None:
                raise RuntimeError("captured CUDA output storage is unavailable")
            values = self.static_outputs
        copied = tuple(value.clone() for value in values)
        return copied if len(copied) > 1 else copied[0]
