#!/usr/bin/env bash
set -euo pipefail
SJCM_PROJECT_ROOT="${SJCM_PROJECT_ROOT:-/mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure}"
SJCM_PYTHON="${SJCM_PYTHON:-/mnt/sda/hf/miniconda3/envs/trellis/bin/python}"
cd "${SJCM_PROJECT_ROOT}/.."
"${SJCM_PYTHON}" -m second_jet_contact_measure.runtime.evaluate "$@"
