from pathlib import Path

from second_jet_contact_measure.bridges.vggt_geometry import VGGTGeometryBridge


def test_offline_vggt_import_and_checkpoint(paths):
    snapshots = sorted(
        Path(
            "/mnt/sda/hf/.cache/huggingface/hub/models--facebook--VGGT-1B/snapshots"
        ).glob("*"),
        key=lambda path: path.name.encode(),
    )
    inspection = VGGTGeometryBridge(paths.vggt_root, snapshots[0]).inspect()
    assert inspection.checkpoint.name == "model.safetensors"
    assert inspection.checkpoint_bytes > 5_000_000_000
