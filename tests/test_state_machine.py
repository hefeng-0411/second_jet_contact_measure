import pytest

from second_jet_contact_measure.orchestration.state_machine import RunState, RunStateMachine


def advance(machine, state):
    return machine.transition(
        state,
        optimizer_step=0,
        data_cursor=0,
        checkpoint_generation=0,
        consensus=True,
        tensors_finite=True,
        contract_hashes=machine.contract_hashes,
    )


def test_legal_and_illegal_transitions():
    machine = RunStateMachine({"1": "hash"})
    advance(machine, RunState.VERIFY_PRIOR_STATE)
    with pytest.raises(ValueError):
        advance(machine, RunState.P1_MANIFOLD_READY)


def test_failure_transition_and_history():
    machine = RunStateMachine({"1": "hash"})
    record = machine.block(
        "finite failure",
        optimizer_step=0,
        data_cursor=0,
        checkpoint_generation=0,
    )
    assert machine.state is RunState.RUN_BLOCKED
    assert record.reason == "finite failure"
    assert machine.manifest_record()["transition_history"][0]["current"] == "RUN_BLOCKED"
