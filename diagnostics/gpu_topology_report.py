"""GPU topology and directed peer-access reporting."""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class GPUTopologyReport:
    """Measured topology text and peer-access matrix."""

    device_count: int
    device_names: tuple[str, ...]
    peer_access: tuple[tuple[bool, ...], ...]
    nvidia_smi_topology: str

    def to_jsonable(self) -> dict[str, object]:
        """Return a deterministic JSON-compatible record."""
        return asdict(self)


def collect_gpu_topology() -> GPUTopologyReport:
    """Enumerate visible devices and peer accessibility without process-mesh setup."""
    count = torch.cuda.device_count()
    names = tuple(torch.cuda.get_device_name(index) for index in range(count))
    peer_rows = []
    for source in range(count):
        peer_rows.append(
            tuple(
                source == target
                or torch.cuda.can_device_access_peer(source, target)
                for target in range(count)
            )
        )
    try:
        result = subprocess.run(
            ["nvidia-smi", "topo", "-m"],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        topology = (result.stdout + result.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        topology = f"ERROR: {exc!s}"
    return GPUTopologyReport(count, names, tuple(peer_rows), topology)
