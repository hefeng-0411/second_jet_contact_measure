"""Native Linux, Python, PyTorch, CUDA, NVCC, and NCCL reporting."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class EnvironmentReport:
    """Observed process and accelerator runtime without inferred success."""

    operating_system: str
    python_executable: str
    python_version: str
    conda_environment: str | None
    conda_prefix: str | None
    torch_version: str
    torch_cuda_version: str | None
    cuda_available: bool
    cuda_device_count: int
    nccl_available: bool
    nccl_version: str | None
    nvcc_path: str | None
    nvcc_output: str
    nvidia_smi_output: str
    devices: tuple[dict[str, object], ...]

    def to_jsonable(self) -> dict[str, object]:
        """Return a deterministic JSON-compatible record."""
        return asdict(self)


def _run(command: list[str]) -> str:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"ERROR: {exc!s}"
    return (result.stdout + result.stderr).strip()


def collect_environment_report() -> EnvironmentReport:
    """Collect runtime facts without changing packages, devices, or environment."""
    devices = tuple(
        {
            "index": index,
            "name": torch.cuda.get_device_name(index),
            "capability": list(torch.cuda.get_device_capability(index)),
            "total_memory": torch.cuda.get_device_properties(index).total_memory,
        }
        for index in range(torch.cuda.device_count())
    )
    nccl_version: str | None = None
    if torch.distributed.is_nccl_available():
        try:
            version = torch.cuda.nccl.version()
            nccl_version = ".".join(str(item) for item in version)
        except (RuntimeError, AttributeError, TypeError):
            nccl_version = "available; runtime version inaccessible"
    nvcc_path = shutil.which("nvcc")
    return EnvironmentReport(
        platform.platform(),
        sys.executable,
        sys.version.replace("\n", " "),
        os.environ.get("CONDA_DEFAULT_ENV"),
        os.environ.get("CONDA_PREFIX"),
        torch.__version__,
        torch.version.cuda,
        torch.cuda.is_available(),
        torch.cuda.device_count(),
        torch.distributed.is_nccl_available(),
        nccl_version,
        nvcc_path,
        _run([nvcc_path, "--version"]) if nvcc_path else "nvcc not found",
        _run(["nvidia-smi"]),
        devices,
    )
