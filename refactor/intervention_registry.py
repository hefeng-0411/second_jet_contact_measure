"""Causal evidence and retain-or-revert decisions for Protocol 6."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

from ..profiling.report import atomic_profile_report


@dataclass(frozen=True)
class InterventionRecord:
    refactor_id: str
    affected_protocol: int
    failure_hypothesis: str
    mathematical_change: str
    source_files: tuple[str, ...]
    expected_metric: str
    expected_computational_effect: str
    controlled_baseline: dict[str, float]
    validation_test: str
    measured_result: dict[str, float]
    measurement_variance: dict[str, float]
    decision: str
    decision_reason: str

    def validate(self) -> None:
        if not self.refactor_id or self.affected_protocol not in range(1, 6):
            raise ValueError("intervention identity is invalid")
        if self.decision not in {"retain", "revert"}:
            raise ValueError("intervention decision must be retain or revert")
        if not self.source_files or not self.validation_test:
            raise ValueError("intervention provenance is incomplete")


class InterventionRegistry:
    def __init__(self, transaction_id: str) -> None:
        if not transaction_id:
            raise ValueError("intervention registry requires a transaction")
        self.transaction_id = transaction_id
        self._records: dict[str, InterventionRecord] = {}

    def add(self, record: InterventionRecord) -> None:
        record.validate()
        if record.refactor_id in self._records:
            raise ValueError(f"duplicate intervention: {record.refactor_id}")
        self._records[record.refactor_id] = record

    @property
    def records(self) -> tuple[InterventionRecord, ...]:
        return tuple(self._records[key] for key in sorted(self._records))

    def report(self, output: str | Path) -> dict[str, object]:
        retained = [
            value.refactor_id
            for value in self.records
            if value.decision == "retain"
        ]
        reverted = [
            value.refactor_id
            for value in self.records
            if value.decision == "revert"
        ]
        report = {
            "status": "passed",
            "transaction_id": self.transaction_id,
            "records": [asdict(value) for value in self.records],
            "retained": retained,
            "reverted": reverted,
        }
        report["sha256"] = atomic_profile_report(output, report)
        return report


def load_intervention_report(path: str | Path) -> dict[str, object]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("status") != "passed":
        raise RuntimeError("intervention report is not valid")
    return value
