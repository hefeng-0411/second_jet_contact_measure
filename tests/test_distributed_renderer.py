import torch

from second_jet_contact_measure.evaluation.distributed_renderer import distributed_render


def test_renderer_microbatch_parity_and_no_gradient():
    indices = torch.arange(5)

    def projector(state, selected):
        return selected.float()[:, None, None, None].expand(-1, 3, 2, 2)

    first = distributed_render(
        object(),
        indices,
        projector,
        view_microbatch=2,
        spatial_group=None,
        g_x=0,
    )
    second = distributed_render(
        object(),
        indices,
        projector,
        view_microbatch=5,
        spatial_group=None,
        g_x=0,
    )
    assert torch.equal(first, second.clamp(0, 1))
    assert not first.requires_grad
