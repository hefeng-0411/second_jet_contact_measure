import torch

from second_jet_contact_measure.evaluation.ssim import gaussian_kernel, ssim


def test_ssim_identity_and_kernel():
    image = torch.rand(2, 3, 16, 16)
    values = ssim(image, image, torch.tensor([True, True]))
    assert torch.allclose(values, torch.ones_like(values), atol=1.0e-6)
    kernel = gaussian_kernel()
    assert kernel.shape == (11, 11)
    assert torch.allclose(kernel.sum(), torch.tensor(1.0))
