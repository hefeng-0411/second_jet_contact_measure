import torch

from second_jet_contact_measure.runtime.cuda_graphs import CapturedTensorCallable


def test_cuda_graph_or_eager_bucket_has_exact_parity():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    value = torch.arange(16, dtype=torch.float32, device=device)
    captured = CapturedTensorCallable(lambda item: item.square() + 3, (value,))
    candidate = captured(value + 1)
    reference = (value + 1).square() + 3
    assert torch.equal(candidate, reference)
