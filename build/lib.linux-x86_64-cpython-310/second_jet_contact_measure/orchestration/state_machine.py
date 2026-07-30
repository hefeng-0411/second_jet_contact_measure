"""Explicit Protocol 5 execution state machine."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time


class RunState(str, Enum):
    BOOTSTRAP = "BOOTSTRAP"
    VERIFY_PRIOR_STATE = "VERIFY_PRIOR_STATE"
    INITIALIZE_DISTRIBUTED = "INITIALIZE_DISTRIBUTED"
    LOAD_CONFIGURATION = "LOAD_CONFIGURATION"
    RESTORE_OR_INITIALIZE = "RESTORE_OR_INITIALIZE"
    LOAD_BATCH = "LOAD_BATCH"
    P1_MANIFOLD_READY = "P1_MANIFOLD_READY"
    P2_STATE_INITIALIZED = "P2_STATE_INITIALIZED"
    P3_STATE_CONVERGED = "P3_STATE_CONVERGED"
    LOSS_ASSEMBLED = "LOSS_ASSEMBLED"
    BACKWARD_COMPLETE = "BACKWARD_COMPLETE"
    GRADIENTS_SYNCHRONIZED = "GRADIENTS_SYNCHRONIZED"
    UPDATE_VALIDATED = "UPDATE_VALIDATED"
    UPDATE_COMMITTED = "UPDATE_COMMITTED"
    CHECKPOINT_COMMITTED = "CHECKPOINT_COMMITTED"
    EVALUATION_READY = "EVALUATION_READY"
    EVALUATION_COMPLETE = "EVALUATION_COMPLETE"
    EXTRACTION_READY = "EXTRACTION_READY"
    EXTRACTION_COMPLETE = "EXTRACTION_COMPLETE"
    RUN_COMPLETE = "RUN_COMPLETE"
    RUN_BLOCKED = "RUN_BLOCKED"


_LINEAR = (
    RunState.BOOTSTRAP,
    RunState.VERIFY_PRIOR_STATE,
    RunState.INITIALIZE_DISTRIBUTED,
    RunState.LOAD_CONFIGURATION,
    RunState.RESTORE_OR_INITIALIZE,
    RunState.LOAD_BATCH,
    RunState.P1_MANIFOLD_READY,
    RunState.P2_STATE_INITIALIZED,
    RunState.P3_STATE_CONVERGED,
    RunState.LOSS_ASSEMBLED,
    RunState.BACKWARD_COMPLETE,
    RunState.GRADIENTS_SYNCHRONIZED,
    RunState.UPDATE_VALIDATED,
    RunState.UPDATE_COMMITTED,
)


def legal_transitions() -> dict[RunState, frozenset[RunState]]:
    transitions: dict[RunState, set[RunState]] = {
        state: {next_state} for state, next_state in zip(_LINEAR[:-1], _LINEAR[1:])
    }
    transitions[RunState.UPDATE_COMMITTED] = {
        RunState.CHECKPOINT_COMMITTED,
        RunState.EVALUATION_READY,
        RunState.LOAD_BATCH,
        RunState.RUN_COMPLETE,
    }
    transitions[RunState.CHECKPOINT_COMMITTED] = {
        RunState.EVALUATION_READY,
        RunState.LOAD_BATCH,
        RunState.RUN_COMPLETE,
    }
    transitions[RunState.EVALUATION_READY] = {RunState.EVALUATION_COMPLETE}
    transitions[RunState.EVALUATION_COMPLETE] = {
        RunState.EXTRACTION_READY,
        RunState.LOAD_BATCH,
        RunState.RUN_COMPLETE,
    }
    transitions[RunState.EXTRACTION_READY] = {RunState.EXTRACTION_COMPLETE}
    transitions[RunState.EXTRACTION_COMPLETE] = {
        RunState.LOAD_BATCH,
        RunState.RUN_COMPLETE,
    }
    transitions[RunState.RUN_COMPLETE] = frozenset()
    transitions[RunState.RUN_BLOCKED] = frozenset()
    for state in RunState:
        if state not in (RunState.RUN_COMPLETE, RunState.RUN_BLOCKED):
            transitions.setdefault(state, set()).add(RunState.RUN_BLOCKED)
    return {state: frozenset(targets) for state, targets in transitions.items()}


LEGAL_TRANSITIONS = legal_transitions()


@dataclass(frozen=True)
class TransitionRecord:
    sequence: int
    previous: str
    current: str
    timestamp_ns: int
    optimizer_step: int
    data_cursor: int
    checkpoint_generation: int
    contract_hashes: dict[str, str]
    reason: str


@dataclass
class RunStateMachine:
    contract_hashes: dict[str, str]
    state: RunState = RunState.BOOTSTRAP
    history: list[TransitionRecord] = field(default_factory=list)

    def transition(
        self,
        target: RunState,
        *,
        optimizer_step: int,
        data_cursor: int,
        checkpoint_generation: int,
        consensus: bool,
        tensors_finite: bool,
        contract_hashes: dict[str, str],
        reason: str = "",
    ) -> TransitionRecord:
        if target not in LEGAL_TRANSITIONS[self.state]:
            raise ValueError(f"illegal state transition {self.state.value}->{target.value}")
        if not consensus and target is not RunState.RUN_BLOCKED:
            raise RuntimeError("state transition lacks global rank consensus")
        if not tensors_finite and target is not RunState.RUN_BLOCKED:
            raise FloatingPointError("state transition contains a nonfinite tensor")
        if contract_hashes != self.contract_hashes and target is not RunState.RUN_BLOCKED:
            raise RuntimeError("state transition contract hashes changed")
        if min(optimizer_step, data_cursor, checkpoint_generation) < 0:
            raise ValueError("state counters must be nonnegative")
        previous = self.state
        self.state = target
        record = TransitionRecord(
            len(self.history),
            previous.value,
            target.value,
            time.time_ns(),
            optimizer_step,
            data_cursor,
            checkpoint_generation,
            dict(sorted(contract_hashes.items())),
            reason,
        )
        self.history.append(record)
        return record

    def block(
        self,
        reason: str,
        *,
        optimizer_step: int,
        data_cursor: int,
        checkpoint_generation: int,
    ) -> TransitionRecord:
        return self.transition(
            RunState.RUN_BLOCKED,
            optimizer_step=optimizer_step,
            data_cursor=data_cursor,
            checkpoint_generation=checkpoint_generation,
            consensus=True,
            tensors_finite=False,
            contract_hashes=self.contract_hashes,
            reason=reason,
        )

    def manifest_record(self) -> dict:
        return {
            "current_state": self.state.value,
            "transition_history": [
                {
                    "sequence": item.sequence,
                    "previous": item.previous,
                    "current": item.current,
                    "timestamp_ns": item.timestamp_ns,
                    "optimizer_step": item.optimizer_step,
                    "data_cursor": item.data_cursor,
                    "checkpoint_generation": item.checkpoint_generation,
                    "contract_hashes": item.contract_hashes,
                    "reason": item.reason,
                }
                for item in self.history
            ],
        }
