"""Unified CPU profiler and CUDA NVTX range annotations."""

from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from typing import Callable, Iterator, ParamSpec, TypeVar

import torch


PROTOCOL_RANGE_NAMES = (
    "P1 decode",
    "P1 pinned staging",
    "P1 H2D",
    "P1 VGGT",
    "P1 ray lift",
    "P1 image jets",
    "P1 sparse archive load",
    "P2 basis support",
    "P2 moment reduction",
    "P2 tensor-ring initialization",
    "P3 energy",
    "P3 gradient",
    "P3 HVP",
    "P3 J action",
    "P3 M action",
    "P3 residual",
    "P3 GMRES",
    "P3 Newton",
    "P3 implicit adjoint",
    "P4 halo pack",
    "P4 halo communication",
    "P4 halo unpack",
    "P4 contact routing",
    "P4 view reduction",
    "P4 global-core synchronization",
    "P5 loss",
    "P5 backward",
    "P5 optimizer",
    "P5 checkpoint",
    "P5 evaluation render",
    "P5 metrics",
    "P5 extraction",
)

_Parameters = ParamSpec("_Parameters")
_Return = TypeVar("_Return")


@contextmanager
def annotated_range(name: str) -> Iterator[None]:
    if not name or not name.strip():
        raise ValueError("profile range name must be nonempty")
    cuda_range = torch.cuda.is_available()
    with torch.profiler.record_function(name):
        if cuda_range:
            torch.cuda.nvtx.range_push(name)
        try:
            yield
        finally:
            if cuda_range:
                torch.cuda.nvtx.range_pop()


def profile_range(
    name: str,
) -> Callable[
    [Callable[_Parameters, _Return]],
    Callable[_Parameters, _Return],
]:
    """Decorate a public operation with one stable profiler/NVTX label."""
    if name not in PROTOCOL_RANGE_NAMES:
        raise ValueError(f"unregistered Protocol 6 profile range: {name}")

    def decorate(
        function: Callable[_Parameters, _Return],
    ) -> Callable[_Parameters, _Return]:
        @wraps(function)
        def wrapped(
            *args: _Parameters.args,
            **kwargs: _Parameters.kwargs,
        ) -> _Return:
            with annotated_range(name):
                return function(*args, **kwargs)

        return wrapped

    return decorate
