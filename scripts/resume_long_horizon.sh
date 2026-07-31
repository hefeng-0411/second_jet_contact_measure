#!/usr/bin/env bash
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate trellis
export PATH="${CONDA_PREFIX}/bin:${PATH}"
hash -r
ENGINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ENGINE_ROOT}/.."
[[ $# -eq 3 ]] || { echo "usage: $0 <gpu-count> <config> <checkpoint>" >&2; exit 2; }
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES before resuming}"
[[ $(awk -F, '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}") -eq $1 ]]
exec torchrun --standalone --nproc_per_node="$1" -m second_jet_contact_measure.runtime.resume_long_horizon --config "$2" --checkpoint "$3"
