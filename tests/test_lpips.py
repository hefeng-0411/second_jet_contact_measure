from pathlib import Path

import pytest
import torch

from second_jet_contact_measure.evaluation.lpips_metric import LocalLPIPSAlex


ALEX = Path("/mnt/sda/hf/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth")
LINEAR = Path("/mnt/sda/hf/miniconda3/envs/mvsplat/lib/python3.10/site-packages/lpips/weights/v0.1/alex.pth")


@pytest.mark.skipif(not (ALEX.is_file() and LINEAR.is_file()), reason="local LPIPS parameters absent")
def test_local_lpips_identity_is_zero_and_frozen():
    metric = LocalLPIPSAlex(
        alexnet_parameter_path=ALEX,
        linear_parameter_path=LINEAR,
    )
    image = torch.rand(1, 3, 64, 64)
    value = metric(image, image)
    assert torch.equal(value, torch.zeros_like(value))
    assert not metric.training
    assert all(not parameter.requires_grad for parameter in metric.parameters())


def test_missing_lpips_parameters_fail_explicitly(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalLPIPSAlex(
            alexnet_parameter_path=tmp_path / "alex.pth",
            linear_parameter_path=tmp_path / "linear.pth",
        )
