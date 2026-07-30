from second_jet_contact_measure.runtime.buffer_arena import (
    BufferArena,
    BufferRequest,
)


def test_buffer_arena_aliases_only_disjoint_lifetimes():
    arena = BufferArena(
        [
            BufferRequest("prefetch", "staging", 1024, 0, 1),
            BufferRequest("solver", "solver", 2048, 1, 2),
            BufferRequest("evaluation", "staging", 1024, 2, 3),
        ],
        device="cpu",
        category_limits={"staging": 2048, "solver": 4096},
    )
    prefetch = arena.handles["prefetch"]
    evaluation = arena.handles["evaluation"]
    solver = arena.handles["solver"]
    assert prefetch.offset == evaluation.offset
    assert solver.offset != prefetch.offset
    assert arena.bytes_view("solver").numel() == 2048
