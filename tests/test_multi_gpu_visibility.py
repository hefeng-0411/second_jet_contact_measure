import torch

from second_jet_contact_measure.diagnostics.gpu_topology_report import collect_gpu_topology


def test_topology_reports_every_visible_device():
    report = collect_gpu_topology()
    assert report.device_count == torch.cuda.device_count()
    assert len(report.peer_access) == report.device_count
    assert all(len(row) == report.device_count for row in report.peer_access)
