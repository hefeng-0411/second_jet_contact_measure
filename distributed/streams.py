"""CUDA stream/event ownership for communication overlap."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class DistributedStreams:
    compute: torch.cuda.Stream
    halo: torch.cuda.Stream
    routing: torch.cuda.Stream
    pack_complete: torch.cuda.Event
    receive_complete: torch.cuda.Event

    @classmethod
    def create(cls, device: torch.device | int | None = None) -> "DistributedStreams":
        return cls(
            compute=torch.cuda.default_stream(device),
            halo=torch.cuda.Stream(device=device),
            routing=torch.cuda.Stream(device=device),
            pack_complete=torch.cuda.Event(),
            receive_complete=torch.cuda.Event(),
        )
