from pathlib import Path

from second_jet_contact_measure.bridges.trellis_environment import (
    TrellisEnvironmentBridge,
)
from second_jet_contact_measure.errors import TrellisEnvironmentError


def test_trellis_bridge_reports_import_or_structured_dependency_failure(paths):
    bridge = TrellisEnvironmentBridge(
        paths.trellis_root,
        paths.trellis_inference_entry,
        Path("/mnt/sda/hf/.cache/huggingface/hub/models--microsoft--TRELLIS-image-large"),
    )
    try:
        inspection = bridge.inspect()
    except TrellisEnvironmentError as error:
        assert "noninteractive import" in str(error)
    else:
        assert inspection.feature_keys == ("indices", "patchtokens")
        assert inspection.feature_resolution == 64
        assert inspection.cached_checkpoints
