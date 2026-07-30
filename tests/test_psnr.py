import torch

from second_jet_contact_measure.evaluation.psnr import psnr


def test_psnr_reference_and_pixel_weighting():
    prediction = torch.zeros(2, 3, 2, 2)
    target = torch.stack((torch.ones(3, 2, 2), torch.full((3, 2, 2), 0.5)))
    mask = torch.tensor([True, True])
    result = psnr(prediction, target, mask)
    assert torch.allclose(result.per_view, torch.tensor([0.0, 6.0205999], dtype=torch.float64))
    expected = -10 * torch.log10(torch.tensor(0.625, dtype=torch.float64))
    assert torch.allclose(result.global_pixel_weighted, expected)


def test_perfect_psnr_is_infinite():
    image = torch.rand(1, 3, 4, 4)
    assert torch.isinf(psnr(image, image, torch.tensor([True])).per_view).all()
