"""CUDA-visible-device discovery without assuming physical index identity."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import subprocess

import torch


@dataclass(frozen=True)
class DeviceRecord:
    logical_index: int
    visible_token: str
    uuid: str
    name: str
    compute_capability: tuple[int, int]
    total_bytes: int
    free_bytes: int
    reserve_bytes: int
    usable_bytes: int
    bus_id: str

    def to_dict(self) -> dict:
        return asdict(self)


def _nvidia_inventory() -> dict[str, tuple[str, str]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,uuid,pci.bus_id",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.run(
            command,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    result: dict[str, tuple[str, str]] = {}
    for line in output.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if len(fields) == 3:
            result[fields[0]] = (fields[1], fields[2])
            result[fields[1]] = (fields[1], fields[2])
    return result


def discover_visible_hardware(
    *,
    reserve_gib: float = 2.0,
    reserve_fraction: float = 0.05,
) -> tuple[DeviceRecord, ...]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for long-horizon training")
    if reserve_gib < 1.5 or not 0.03 <= reserve_fraction <= 0.08:
        raise ValueError("invalid CUDA safety reserve")
    count = torch.cuda.device_count()
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    tokens = [value.strip() for value in visible.split(",") if value.strip()]
    if tokens and len(tokens) != count:
        raise RuntimeError("CUDA_VISIBLE_DEVICES does not match the CUDA logical device count")
    if not tokens:
        tokens = [str(index) for index in range(count)]
    inventory = _nvidia_inventory()
    records = []
    for logical in range(count):
        properties = torch.cuda.get_device_properties(logical)
        with torch.cuda.device(logical):
            free_bytes, total_bytes = torch.cuda.mem_get_info()
        reserve = max(int(reserve_gib * 1024**3), int(reserve_fraction * total_bytes))
        token = tokens[logical]
        uuid, bus_id = inventory.get(token, (token if token.startswith("GPU-") else "", ""))
        records.append(
            DeviceRecord(
                logical,
                token,
                uuid,
                properties.name,
                (properties.major, properties.minor),
                int(total_bytes),
                int(free_bytes),
                reserve,
                max(0, int(free_bytes) - reserve),
                bus_id,
            )
        )
    return tuple(records)
