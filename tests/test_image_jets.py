import torch

from second_jet_contact_measure.geometry.image_jets import (
    derivative_kernels,
    pack_second_image_jets,
    second_image_jet_reference,
)


def test_derivative_moments_and_polynomial_interior():
    kernels = derivative_kernels()
    t = torch.tensor([-1.0, 0.0, 1.0])
    assert torch.equal(kernels.first.sum(), torch.tensor(0.0))
    assert torch.equal(kernels.first @ t, torch.tensor(1.0))
    assert torch.equal(kernels.second.sum(), torch.tensor(0.0))
    assert torch.equal(kernels.second @ t, torch.tensor(0.0))
    assert torch.equal(kernels.second @ t.square(), torch.tensor(2.0))
    rows, columns = torch.meshgrid(torch.arange(7.0), torch.arange(9.0), indexing="ij")
    image = (columns.square() + 3.0 * rows + rows * columns)[None, None]
    images = image.expand(1, 3, 7, 9).contiguous()
    jet = second_image_jet_reference(images)
    assert torch.allclose(jet[:, 3:6, 2:-2, 2:-2], (2 * columns + rows)[None, None, 2:-2, 2:-2])
    assert torch.allclose(jet[:, 9:12, 2:-2, 2:-2], torch.full((1, 3, 3, 5), 2.0))
    packed = pack_second_image_jets(
        images,
        torch.ones(1, 7, 9),
        torch.ones(1, 7, 9),
        torch.zeros(1, 7, 9),
        torch.ones(1, dtype=torch.bool),
    )
    assert packed.shape == (63, 32)
    assert torch.count_nonzero(packed[:, 22:]) == 0
