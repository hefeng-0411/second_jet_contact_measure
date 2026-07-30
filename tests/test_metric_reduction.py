import torch

from second_jet_contact_measure.evaluation.metric_accumulator import MetricAccumulator
from second_jet_contact_measure.evaluation.metric_reduction import (
    assemble_per_view_table,
    reduce_accumulator,
)


def test_metric_scalar_reduction_and_table_ownership():
    accumulator = MetricAccumulator.allocate("cpu")
    accumulator.add_psnr(
        torch.tensor([3.0], dtype=torch.float64),
        torch.tensor([12.0], dtype=torch.float64),
        torch.tensor([6.0205999], dtype=torch.float64),
    )
    accumulator.add_ssim(torch.tensor([0.8]))
    accumulator.add_lpips(torch.tensor([0.2]))
    result = reduce_accumulator(accumulator)
    assert abs(result["global_pixel_weighted_psnr"] - 6.0205999) < 1.0e-6
    table = torch.tensor([[0.0, 1.0, 0.8, 0.2]])
    assert torch.equal(assemble_per_view_table(table, torch.tensor([1.0])), table)
