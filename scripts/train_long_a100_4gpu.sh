#!/usr/bin/env bash
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate trellis
export PATH="${CONDA_PREFIX}/bin:${PATH}"
hash -r
ENGINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ENGINE_ROOT}/.."
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to exactly four device IDs}"
[[ $(awk -F, '{print NF}' <<<"${CUDA_VISIBLE_DEVICES}") -eq 4 ]]
mkdir -p "${ENGINE_ROOT}/runs/a100_4gpu_long/logs"
nvidia-smi topo -m > "${ENGINE_ROOT}/runs/a100_4gpu_long/logs/topology.txt"
TORCHRUN_ARGS=(
  --standalone
  --nproc_per_node=4
  --log-dir "${ENGINE_ROOT}/runs/a100_4gpu_long/logs/torchrun"
  --redirects 3
  --tee 3
  -m second_jet_contact_measure.runtime.train_long_horizon
  --config "${ENGINE_ROOT}/configs/protocol7/a100_4gpu_long.yaml"
)
printf '%q ' torchrun "${TORCHRUN_ARGS[@]}" > "${ENGINE_ROOT}/runs/a100_4gpu_long/logs/invocation.txt"
exec torchrun "${TORCHRUN_ARGS[@]}"
