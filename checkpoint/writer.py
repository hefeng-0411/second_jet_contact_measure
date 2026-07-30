"""Atomic unique-owner Protocol 5 checkpoint writer."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil

import torch
import torch.distributed as dist

from .integrity import file_sha256, tensor_sha256
from .schema import CHECKPOINT_VERSION, DataCursor, TensorRecord
from .tensor_index import records_cover_lattice


def _save_torch_fsynced(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        torch.save(value, handle)
        handle.flush()
        os.fsync(handle.fileno())


def _save_json_fsynced(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class CheckpointWriter:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def write(
        self,
        *,
        step: int,
        generation: int,
        rank: int,
        world_size: int,
        g_x: int,
        g_v: int,
        process_grid: tuple[int, int],
        lattice_shape: tuple[int, int, int],
        spatial_bounds: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
        spatial_tensors: dict[str, torch.Tensor],
        global_parameters: dict[str, torch.Tensor],
        optimizer_state: dict,
        scheduler_state: dict,
        global_state: dict,
        object_states: dict[str, dict],
        data_cursor: DataCursor,
        rng_state: torch.Tensor,
        contracts: dict[str, Path],
        contract_hashes: dict[str, str],
        dataset_schema_hash: str,
        source_code_hash_policy: dict,
    ) -> Path:
        if step < 0 or generation < 0:
            raise ValueError("checkpoint counters must be nonnegative")
        name = f"step_{step:012d}"
        temporary = self.root / f"{name}.tmp"
        committed = self.root / name
        if committed.exists():
            raise FileExistsError(f"committed checkpoint already exists: {committed}")
        if rank == 0:
            self.root.mkdir(parents=True, exist_ok=True)
            if temporary.exists():
                shutil.rmtree(temporary)
            temporary.mkdir()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        local_files: dict[str, str] = {}
        local_records: list[TensorRecord] = []
        if rank == 0:
            global_payloads = {
                "global/parameters.pt": global_parameters,
                "global/optimizer.pt": optimizer_state,
                "global/scheduler.pt": scheduler_state,
                "global/global_state.json": global_state,
                "rng/global.pt": rng_state,
                "rng/data_cursor.json": data_cursor.to_dict(),
            }
            for relative, value in global_payloads.items():
                path = temporary / relative
                if relative.endswith(".json"):
                    _save_json_fsynced(path, value)
                else:
                    _save_torch_fsynced(path, value)
                local_files[relative] = file_sha256(path)
            for number, source in sorted(contracts.items()):
                relative = f"contracts/protocol{number}_contract.json"
                destination = temporary / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                with source.open("rb") as reader, destination.open("wb") as writer:
                    writer.write(reader.read())
                    writer.flush()
                    os.fsync(writer.fileno())
                local_files[relative] = file_sha256(destination)
            for uid, payload in sorted(object_states.items()):
                state_manifest = dict(payload.get("manifest", {}))
                state_manifest["uid"] = uid
                manifest_path = temporary / "objects" / uid / "state_manifest.json"
                _save_json_fsynced(manifest_path, state_manifest)
                relative = str(manifest_path.relative_to(temporary))
                local_files[relative] = file_sha256(manifest_path)
                globals_value = payload.get("global_cores")
                if globals_value is not None:
                    core_path = temporary / "objects" / uid / "global_cores.pt"
                    _save_torch_fsynced(core_path, globals_value)
                    core_relative = str(core_path.relative_to(temporary))
                    local_files[core_relative] = file_sha256(core_path)
        if g_v == 0:
            shard_path = temporary / "spatial" / f"shard_{g_x:06d}.pt"
            cpu_tensors = {
                name: value.detach().cpu().contiguous()
                for name, value in sorted(spatial_tensors.items())
            }
            _save_torch_fsynced(shard_path, cpu_tensors)
            relative = str(shard_path.relative_to(temporary))
            local_files[relative] = file_sha256(shard_path)
            for tensor_name, tensor in cpu_tensors.items():
                padding = [0 for _ in tensor.shape]
                local_records.append(
                    TensorRecord(
                        relative,
                        tensor_name,
                        [list(bound) for bound in spatial_bounds],
                        list(tensor.shape),
                        list(tensor.shape),
                        str(tensor.dtype),
                        list(tensor.stride()),
                        padding,
                        rank,
                        g_x,
                        contract_hashes["5"],
                        tensor_sha256(tensor),
                    )
                )
            for uid, payload in sorted(object_states.items()):
                spatial_value = payload.get("spatial")
                if spatial_value is not None:
                    path = temporary / "objects" / uid / f"spatial_{g_x:06d}.pt"
                    _save_torch_fsynced(path, spatial_value.detach().cpu().contiguous())
                    uid_relative = str(path.relative_to(temporary))
                    local_files[uid_relative] = file_sha256(path)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        if rank == 0:
            file_records = self._scan_hashes(temporary)
            tensor_records = self._read_tensor_records(
                temporary,
                process_grid[0],
                lattice_shape,
                contract_hashes["5"],
            )
            gx_records = [
                record for record in tensor_records if record.tensor_name == "gx"
            ]
            if gx_records and not records_cover_lattice(gx_records, lattice_shape):
                raise RuntimeError("checkpoint spatial shards do not cover the lattice exactly")
            tensor_index = {
                "records": [record.to_dict() for record in tensor_records],
            }
            tensor_index_path = temporary / "tensor_index.json"
            _save_json_fsynced(tensor_index_path, tensor_index)
            file_records["tensor_index.json"] = file_sha256(tensor_index_path)
            hashes_path = temporary / "hashes.json"
            _save_json_fsynced(hashes_path, {"files": file_records})
            file_records["hashes.json"] = file_sha256(hashes_path)
            manifest = {
                "checkpoint_version": CHECKPOINT_VERSION,
                "status": "COMMITTED",
                "step": step,
                "generation": generation,
                "world_size": world_size,
                "process_grid": list(process_grid),
                "lattice_shape": list(lattice_shape),
                "contract_hashes": dict(sorted(contract_hashes.items())),
                "dataset_schema_hash": dataset_schema_hash,
                "source_code_hash_policy": source_code_hash_policy,
                "files": dict(sorted(file_records.items())),
                "tensor_records": [record.to_dict() for record in tensor_records],
            }
            manifest_path = temporary / "manifest.json"
            _save_json_fsynced(manifest_path, manifest)
            _fsync_directory(temporary)
            os.replace(temporary, committed)
            _fsync_directory(self.root)
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        return committed

    @staticmethod
    def _scan_hashes(root: Path) -> dict[str, str]:
        return {
            str(path.relative_to(root)): file_sha256(path)
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.name not in {"manifest.json", "hashes.json"}
        }

    @staticmethod
    def _read_tensor_records(
        root: Path,
        spatial_count: int,
        lattice_shape: tuple[int, int, int],
        contract_hash: str,
    ) -> list[TensorRecord]:
        from ..distributed.spatial_partition import SpatialPartition, choose_spatial_grid

        grid = choose_spatial_grid(lattice_shape, spatial_count)
        records: list[TensorRecord] = []
        for coordinate in range(spatial_count):
            path = root / "spatial" / f"shard_{coordinate:06d}.pt"
            if not path.is_file():
                raise FileNotFoundError(f"missing spatial checkpoint shard {coordinate}")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            partition = SpatialPartition(lattice_shape, grid, coordinate)
            bounds = [list(bound) for bound in partition.bounds_xyz]
            for name, tensor in sorted(payload.items()):
                records.append(
                    TensorRecord(
                        str(path.relative_to(root)),
                        name,
                        bounds,
                        list(tensor.shape),
                        list(tensor.shape),
                        str(tensor.dtype),
                        list(tensor.stride()),
                        [0 for _ in tensor.shape],
                        coordinate,
                        coordinate,
                        contract_hash,
                        tensor_sha256(tensor),
                    )
                )
        return records
