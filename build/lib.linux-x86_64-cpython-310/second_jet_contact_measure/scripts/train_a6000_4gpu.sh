#!/usr/bin/env bash
set -euo pipefail
SJCM_PROJECT_ROOT="${SJCM_PROJECT_ROOT:-/mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure}"
SJCM_PYTHON="${SJCM_PYTHON:-/mnt/sda/hf/miniconda3/envs/trellis/bin/python}"
cd "${SJCM_PROJECT_ROOT}/.."
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}" "${SJCM_PYTHON}" -m torch.distributed.run --standalone --nproc-per-node=4 -m second_jet_contact_measure.runtime.train --config "${SJCM_PROJECT_ROOT}/configs/a6000_4gpu.yaml" "$@"
