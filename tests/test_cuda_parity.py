import torch

from second_jet_contact_measure.geometry.image_jets import second_image_jet_reference
from second_jet_contact_measure.kernels import image_jets, ray_lift


def test_cuda_or_reference_routing_parity():
    image = torch.arange(3 * 6 * 7, dtype=torch.float32).reshape(1, 3, 6, 7) / 100.0
    if torch.cuda.is_available():
        cuda_image = image.cuda()
        accelerated = image_jets(cuda_image).cpu()
        assert torch.allclose(accelerated, second_image_jet_reference(image), atol=1.0e-6)
        q = torch.tensor([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]], device="cuda")
        metric = torch.diag(torch.tensor([2.0, 3.0, 4.0], device="cuda"))[None]
        batch = torch.zeros(2, dtype=torch.int32, device="cuda")
        output = ray_lift(q, metric, batch, 1.0e-12)
        norm = torch.einsum("ri,ij,rj->r", output, metric[0], output)
        assert torch.allclose(norm, torch.ones_like(norm), atol=1.0e-6)
    else:
        assert torch.equal(image_jets(image), second_image_jet_reference(image))
