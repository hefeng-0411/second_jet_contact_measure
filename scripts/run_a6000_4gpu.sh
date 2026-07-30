#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHONPATH="$(dirname "$ROOT")${PYTHONPATH:+:$PYTHONPATH}" /mnt/sda/hf/miniconda3/envs/trellis/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 -m second_jet_contact_measure.runtime.launch --config "$ROOT/configs/a6000_4gpu.yaml" "$@"
