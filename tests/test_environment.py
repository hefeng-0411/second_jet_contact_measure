from second_jet_contact_measure.diagnostics.environment_report import (
    collect_environment_report,
)


def test_environment_report_is_self_consistent():
    report = collect_environment_report()
    assert report.torch_version
    assert report.cuda_device_count == len(report.devices)
    assert report.nccl_available is True
    assert report.nvcc_path is not None
