"""Reconstruction asset-manifest construction."""

from __future__ import annotations


def reconstruction_manifest(
    *,
    uid: str,
    checkpoint_path: str,
    checkpoint_hash: str,
    source_artifact_hashes: dict[str, str],
    contract_hashes: dict[str, str],
    chart_transform: list[list[float]],
    inverse_chart_transform: list[list[float]],
    box_metric: list[list[float]],
    active_support_threshold: float,
    mesh_threshold: float,
    quadrature_configuration: dict,
    gaussian_configuration: dict,
    outputs: dict[str, dict],
    trellis_schema: dict,
    vggt_schema: dict,
    residuals: dict[str, float],
) -> dict:
    return {
        "UID": uid,
        "checkpoint_path": checkpoint_path,
        "checkpoint_hash": checkpoint_hash,
        "source_artifact_hashes": source_artifact_hashes,
        "contract_hashes": contract_hashes,
        "normalized_chart_transform": chart_transform,
        "inverse_chart_transform": inverse_chart_transform,
        "box_metric": box_metric,
        "active_support_threshold": active_support_threshold,
        "mesh_threshold": mesh_threshold,
        "quadrature_configuration": quadrature_configuration,
        "Gaussian_scale_configuration": gaussian_configuration,
        "output_tensors": outputs,
        "coordinate_charts": {
            "normalized": "anisotropic_bounding_box_xi",
            "raw": "artifact_world",
        },
        "TRELLIS_archive_schema": trellis_schema,
        "VGGT_projection_schema": vggt_schema,
        "extraction_test_residuals": residuals,
    }
