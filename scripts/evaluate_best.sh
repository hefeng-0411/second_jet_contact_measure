#!/usr/bin/env bash
set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate trellis
export PATH="${CONDA_PREFIX}/bin:${PATH}"
hash -r
ENGINE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ENGINE_ROOT}/.."
[[ $# -ge 1 ]] || { echo "usage: $0 <run-root> [promotion]" >&2; exit 2; }
exec python -m second_jet_contact_measure.runtime.evaluate_best --run-root "$1" --promotion "${2:-best_apex}" --evaluation-manifolds eval_70 eval_90
