"""Macroscopic state transitions synchronized at committed-step boundaries."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class LongState(str, Enum):
    BOOTSTRAP = "BOOTSTRAP"
    DISCOVER_HARDWARE = "DISCOVER_HARDWARE"
    CALIBRATE_VRAM = "CALIBRATE_VRAM"
    BUILD_GLOBAL_DATA_STREAM = "BUILD_GLOBAL_DATA_STREAM"
    RESTORE_OR_INITIALIZE = "RESTORE_OR_INITIALIZE"
    TRAINING_ACTIVE = "TRAINING_ACTIVE"
    OPTIMIZER_COMMIT = "OPTIMIZER_COMMIT"
    EMA_UPDATE = "EMA_UPDATE"
    SCHEDULER_UPDATE = "SCHEDULER_UPDATE"
    CHECKPOINT_SNAPSHOT = "CHECKPOINT_SNAPSHOT"
    VALIDATION_DISPATCH = "VALIDATION_DISPATCH"
    VALIDATION_POLL = "VALIDATION_POLL"
    GRACEFUL_STOP_REQUESTED = "GRACEFUL_STOP_REQUESTED"
    FINAL_CHECKPOINT = "FINAL_CHECKPOINT"
    FINAL_EVALUATION = "FINAL_EVALUATION"
    FINAL_EXTRACTION = "FINAL_EXTRACTION"
    RUN_COMPLETE = "RUN_COMPLETE"
    RUN_BLOCKED = "RUN_BLOCKED"


@dataclass
class LongHorizonStateMachine:
    state: LongState = LongState.BOOTSTRAP
    global_step: int = 0
    dataset_cursor: int = 0
    history: list[dict] = field(default_factory=list)

    def transition(self, target: LongState, *, committed_boundary: bool = False) -> None:
        guarded = {
            LongState.EMA_UPDATE,
            LongState.SCHEDULER_UPDATE,
            LongState.CHECKPOINT_SNAPSHOT,
            LongState.VALIDATION_DISPATCH,
        }
        if target in guarded and not committed_boundary:
            raise RuntimeError(f"{target.value} requires a committed optimizer boundary")
        if self.state in {LongState.RUN_COMPLETE, LongState.RUN_BLOCKED}:
            raise RuntimeError("terminal run state cannot transition")
        self.history.append(
            {
                "sequence": len(self.history),
                "previous": self.state.value,
                "current": target.value,
                "global_step": self.global_step,
                "dataset_cursor": self.dataset_cursor,
            }
        )
        self.state = target

    def record_commit(self, *, global_step: int, dataset_cursor: int) -> None:
        if global_step != self.global_step + 1:
            raise ValueError("optimizer commits must be consecutive")
        if dataset_cursor < self.dataset_cursor:
            raise ValueError("dataset cursor cannot move backward")
        self.global_step = global_step
        self.dataset_cursor = dataset_cursor
        self.transition(LongState.OPTIMIZER_COMMIT, committed_boundary=True)
