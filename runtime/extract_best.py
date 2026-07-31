"""Extract deterministic assets from a promoted EMA checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..long_horizon.checkpoint import load_long_checkpoint
from .best_common import materialize_ema_terminal, resolve_checkpoint
from .extract import extract_reconstruction


def extract_long_checkpoint(
    checkpoint: str | Path,
    *,
    output_root: str | Path,
    device: torch.device | str = "cuda:0",
) -> dict:
    payload = load_long_checkpoint(checkpoint, device="cpu")
    initialization, forward = materialize_ema_terminal(payload, device=device)
    reports = {}
    staging = Path(output_root) / ".reconstruction_staging"
    staging.mkdir(parents=True, exist_ok=True)
    state = forward.terminal_state
    ema_parameters = payload["ema"]["shadow"]
    for batch, uid in enumerate(initialization.uids):
        reconstruction = staging / f"{uid}.pt"
        torch.save(
            {
                "UID": uid,
                "gx": state.gx[batch : batch + 1].detach().cpu(),
                "gn": state.gn[batch : batch + 1].detach().cpu(),
                "gb": state.gb[batch : batch + 1].detach().cpu(),
                "ga": state.ga[batch : batch + 1].detach().cpu(),
                "lattice_shape": list(state.layout.lattice_shape),
                "checkpoint_schema_version": payload["checkpoint_schema_version"],
                "coordinate_chart": "anisotropic_bounding_box_xi",
            },
            reconstruction,
        )
        reports[uid] = extract_reconstruction(
            reconstruction,
            checkpoint=checkpoint,
            output_root=output_root,
            device=device,
            spatial_tile=int(payload["capacity"]["contact_chunk"]),
            parameter_override=ema_parameters,
        )
    mesh_valid = all(item["mesh_faces"] > 0 for item in reports.values())
    gaussian_covariance_valid = all(
        item["active_support_count"] > 0 for item in reports.values()
    )
    return {
        "completion_status": "COMMITTED",
        "checkpoint": str(Path(checkpoint).resolve()),
        "ema_updates": int(payload["ema"]["updates"]),
        "mesh_valid": mesh_valid,
        "gaussian_covariance_valid": gaussian_covariance_valid,
        "asset_valid": (
            all(item["status"] == "passed" for item in reports.values())
            and mesh_valid
            and gaussian_covariance_valid
        ),
        "uids": reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--promotion", default="best_apex")
    parser.add_argument("--run-root", default="runs/long_horizon")
    parser.add_argument("--output-root", default="outputs/best_apex")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--export-trellis", action="store_true")
    parser.add_argument("--export-vggt", action="store_true")
    parser.add_argument("--export-gaussians", action="store_true")
    parser.add_argument("--export-mesh", action="store_true")
    args = parser.parse_args()
    if not any((args.export_trellis, args.export_vggt, args.export_gaussians, args.export_mesh)):
        raise ValueError("at least one asset export must be requested")
    checkpoint = resolve_checkpoint(args.run_root, args.promotion)
    report = extract_long_checkpoint(
        checkpoint,
        output_root=args.output_root,
        device=args.device,
    )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
