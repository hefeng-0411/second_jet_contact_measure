"""Strict committed-checkpoint reader."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .integrity import verify_file, verify_tensor
from .manifest import validate_manifest
from .reshard import restore_spatial_tensor
from .schema import TensorRecord
from .tensor_index import records_cover_lattice


class CheckpointReader:
    def __init__(
        self,
        path: str | Path,
    ) -> None:
        self.path = Path(path)
        if self.path.name.endswith(".tmp"):
            raise ValueError("temporary checkpoint directories are not resumable")
        manifest_path = self.path / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError("checkpoint manifest is missing")
        self.manifest = json.loads(manifest_path.read_text())
        validate_manifest(self.manifest)
        for relative, expected in self.manifest["files"].items():
            verify_file(self.path / relative, expected)
        self.records = [
            TensorRecord.from_dict(item)
            for item in self.manifest["tensor_records"]
        ]
        gx_records = [item for item in self.records if item.tensor_name == "gx"]
        if gx_records and not records_cover_lattice(
            gx_records,
            self.manifest["lattice_shape"],
        ):
            raise RuntimeError("checkpoint spatial coverage is incomplete or overlapping")
        self._verify_tensors()

    def _verify_tensors(self) -> None:
        cache: dict[str, dict[str, torch.Tensor]] = {}
        for record in self.records:
            if record.path not in cache:
                cache[record.path] = torch.load(
                    self.path / record.path,
                    map_location="cpu",
                    weights_only=False,
                )
            verify_tensor(cache[record.path][record.tensor_name], record)

    def global_parameters(self, device: torch.device | str = "cpu") -> dict:
        return torch.load(
            self.path / "global" / "parameters.pt",
            map_location=device,
            weights_only=False,
        )

    def optimizer_state(self, device: torch.device | str = "cpu") -> dict:
        return torch.load(
            self.path / "global" / "optimizer.pt",
            map_location=device,
            weights_only=False,
        )

    def scheduler_state(self) -> dict:
        return torch.load(
            self.path / "global" / "scheduler.pt",
            map_location="cpu",
            weights_only=False,
        )

    def ema_state(self, device: torch.device | str = "cpu") -> dict:
        return torch.load(
            self.path / "global" / "ema.pt",
            map_location=device,
            weights_only=False,
        )

    def capacity_profile(self) -> dict:
        return torch.load(
            self.path / "global" / "capacity.pt",
            map_location="cpu",
            weights_only=False,
        )

    def data_cursor(self) -> dict:
        return json.loads((self.path / "rng" / "data_cursor.json").read_text())

    def spatial_tensor(
        self,
        name: str,
        new_bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
        *,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        selected = [item for item in self.records if item.tensor_name == name]
        if not selected:
            raise KeyError(f"checkpoint has no spatial tensor named {name}")
        return restore_spatial_tensor(self.path, selected, new_bounds, device=device)
