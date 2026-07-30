"""Checkpoint schema records."""

from __future__ import annotations

from dataclasses import asdict, dataclass


CHECKPOINT_VERSION = 5


@dataclass(frozen=True)
class TensorRecord:
    path: str
    tensor_name: str
    global_lattice_bounds: list[list[int]]
    logical_shape: list[int]
    physical_shape: list[int]
    dtype: str
    stride: list[int]
    padding: list[int]
    source_rank: int
    spatial_coordinate: int
    contract_hash: str
    tensor_hash: str

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict) -> "TensorRecord":
        return cls(**value)


@dataclass(frozen=True)
class DataCursor:
    epoch: int
    global_step: int
    batch_index: int
    uid_order_hash: str
    global_seed: int

    def to_dict(self) -> dict:
        return asdict(self)
