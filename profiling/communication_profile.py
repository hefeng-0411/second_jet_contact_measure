"""Message, NCCL, and visible-communication accounting."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class CommunicationRecord:
    operation: str
    peer_or_group: str
    bytes: int
    pack_seconds: float
    communication_seconds: float
    visible_seconds: float
    unpack_seconds: float

    @property
    def overlap_efficiency(self) -> float:
        if self.communication_seconds <= 0:
            return 1.0
        return 1.0 - min(
            self.visible_seconds / self.communication_seconds,
            1.0,
        )


@dataclass
class CommunicationProfile:
    records: list[CommunicationRecord] = field(default_factory=list)

    def add(self, record: CommunicationRecord) -> None:
        if min(
            record.bytes,
            record.pack_seconds,
            record.communication_seconds,
            record.visible_seconds,
            record.unpack_seconds,
        ) < 0:
            raise ValueError("communication measurements must be nonnegative")
        self.records.append(record)

    def report(self) -> dict[str, object]:
        total_bytes = sum(item.bytes for item in self.records)
        total_comm = sum(item.communication_seconds for item in self.records)
        visible = sum(item.visible_seconds for item in self.records)
        return {
            "message_count": len(self.records),
            "total_bytes": total_bytes,
            "average_message_bytes": (
                total_bytes / len(self.records) if self.records else 0.0
            ),
            "pack_seconds": sum(item.pack_seconds for item in self.records),
            "communication_seconds": total_comm,
            "visible_communication_seconds": visible,
            "unpack_seconds": sum(item.unpack_seconds for item in self.records),
            "overlap_efficiency": (
                1.0 - min(visible / total_comm, 1.0) if total_comm > 0 else 1.0
            ),
        }
