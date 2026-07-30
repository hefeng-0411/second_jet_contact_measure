# Second-Jet Contact Measure

Deterministic geometric lifting, tensor-ring initialization, metriplectic
evolution, and direct NCCL multi-GPU execution for MeshFleet/TRELLIS artifacts.

The repository implements five connected protocols:

1. **Manifold ingestion and geometric lifting** with tolerant artifact loading,
   explicit validity masks, independent full/conditioning camera banks, and a
   shared normalized metric chart.
2. **Tensor-ring contact-measure initialization** with padded Ampere-friendly
   ranks and no dense joint coefficient tensor.
3. **Metriplectic implicit evolution** with a Gonzalez discrete gradient,
   matrix-free Jacobian/Hessian actions, Newton–GMRES, and an implicit adjoint.
4. **Direct multi-GPU execution** with a 2D spatial/view process mesh,
   width-two staged halo exchange, contact routing, distributed reductions,
   checkpoint resharding, and A6000/A100 launch configurations.
5. **End-to-end orchestration** with an explicit lifecycle state machine,
   implicit-adjoint training, direct AdamW, two-phase update commit, atomic
   zero-redundancy checkpoints, independent-manifold evaluation, and
   TRELLIS/VGGT/Gaussian/mesh extraction.

The persisted execution ledger reports all five protocols complete. The
accepted local build was tested end to end on 2, 3, and 4 NVIDIA RTX A6000
GPUs. A100 support is configuration- and binary-audited but not benchmarked.

## What “run the full system” means

The complete operational gate is
`runtime.validate_end_to_end`. It runs a retained physical UID through:

```text
P1 load → P2 initialize → P3 solve/adjoint → P4 communication
→ objective → gradient synchronization → AdamW commit
→ atomic checkpoint → strict resume → evaluation → extraction
```

Run it on every available topology with the commands in the next section.
`tools/validate_protocol5.py --full` separately runs the complete regression
suite. The earlier `tools/validate_full_pipeline.py` and
`tools/validate_protocol4.py` remain useful lower-level diagnostic gates.

## Protocol 5 end-to-end tutorial

The commands below are the shortest reproducible route from a fresh shell to
training, evaluation, and exported assets.

### Step 1: activate the verified environment

```bash
cd /mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate trellis

export PYTHONPATH=/mnt/sda/hf/MVG/Base/MeshFleet${PYTHONPATH:+:$PYTHONPATH}
export CUDA_HOME=/usr/local/cuda-11.8
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
export HF_HUB_OFFLINE=1
```

### Step 2: verify GPUs, paths, and local metric weights

```bash
nvidia-smi
python tools/inspect_environment.py
python tools/inspect_artifacts.py

test -f /mnt/sda/hf/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth
test -f /mnt/sda/hf/miniconda3/envs/mvsplat/lib/python3.10/site-packages/lpips/weights/v0.1/alex.pth
```

The LPIPS files must be local; evaluation never downloads weights. A missing
dataset artifact is tolerated by Protocol 1 and represented by a zero/identity
tensor plus a false validity mask.

### Step 3: build and test

```bash
MAX_JOBS=8 python setup.py build_ext --inplace
CUDA_VISIBLE_DEVICES=0 python -m pytest -q
```

### Step 4: train one deterministic physical-UID step

Choose exactly one topology:

```bash
# 2 × RTX A6000
CUDA_VISIBLE_DEVICES=0,1 ./scripts/train_a6000_2gpu.sh \
  --checkpoint-root /mnt/sda/hf/MVG/Base/MeshFleet/protocol5_runs/manual_2gpu/checkpoints \
  --report diagnostics/manual_2gpu_training.json

# 3 × RTX A6000
CUDA_VISIBLE_DEVICES=0,1,2 ./scripts/train_a6000_3gpu.sh \
  --checkpoint-root /mnt/sda/hf/MVG/Base/MeshFleet/protocol5_runs/manual_3gpu/checkpoints \
  --report diagnostics/manual_3gpu_training.json

# 4 × RTX A6000
CUDA_VISIBLE_DEVICES=0,1,2,3 ./scripts/train_a6000_4gpu.sh \
  --checkpoint-root /mnt/sda/hf/MVG/Base/MeshFleet/protocol5_runs/manual_4gpu/checkpoints \
  --report diagnostics/manual_4gpu_training.json
```

If `--uid` is omitted, the first retained UID is selected deterministically.
The committed checkpoint is named `step_000000000001`. Checkpoint roots are
append-only: choose a fresh root for a new run instead of overwriting a
committed step.

The training scripts enable collective memory auto-tuning. You choose the
physical GPU serials and count with `CUDA_VISIBLE_DEVICES`; `torchrun` maps
their listed order to local ranks. Before allocating Protocol 4 buffers, every
rank probes `cudaMemGetInfo`, reduces the free-memory values with `MIN`, keeps
the configured reserve, and chooses the largest safe training batch,
evaluation view microbatch, and extraction spatial tile. Preview the exact
choice without training:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m second_jet_contact_measure.runtime.resource_planner \
  --config configs/a6000_2gpu.yaml \
  --output diagnostics/manual_2gpu_resource_plan.json
```

The minimum across selected GPUs is intentional: one busy or smaller GPU
limits a synchronous process mesh. To use more capacity, select equally free
GPUs or reduce `memory_reserve_gib` only after measuring the full workload.
Production overrides are explicit:

```bash
CUDA_VISIBLE_DEVICES=0,1 ./scripts/train_a6000_2gpu.sh \
  --max-batch-size 256 \
  --memory-target-fraction 0.92 \
  --memory-reserve-gib 3 \
  --checkpoint-root /absolute/fresh/checkpoint/root
```

For a fixed-size numerical comparison, use
`--disable-memory-autotune --batch-size N --max-batch-size N`. Auto-tuning
never changes FP32 masters, solver tolerances, metric definitions, loss
ownership, TF32 policy, UID order, or validity normalization. Batch-additive
energy and exact valid counts keep per-sample numerical semantics invariant;
only independent work dimensions are enlarged.

### Step 5: inspect and resume the checkpoint

```bash
CHECKPOINT=/mnt/sda/hf/MVG/Base/MeshFleet/protocol5_runs/manual_2gpu/checkpoints/step_000000000001

python -m second_jet_contact_measure.tools.inspect_checkpoint \
  "$CHECKPOINT"

./scripts/resume_training.sh --checkpoint "$CHECKPOINT"
```

Strict resume verifies every file and tensor hash, all five contract hashes,
the dataset-schema identity, optimizer moments, scheduler state, data cursor,
UID order, view selections, seed, and terminal object state before returning
the next batch index.

### Step 6: reconstruct and evaluate

```bash
UID=001f842de61f316d9cf53446ee30bb120ba9d830de2a9f29e6b1e88352f41c53
RECONSTRUCTION=/mnt/sda/hf/MVG/Base/MeshFleet/protocol5_runs/manual_2gpu/reconstruction/${UID}.pt

python -m second_jet_contact_measure.runtime.reconstruct \
  --checkpoint "$CHECKPOINT" \
  --output "$RECONSTRUCTION" \
  --device cuda:0

./scripts/evaluate_checkpoint.sh \
  --checkpoint "$CHECKPOINT" \
  --output-root /mnt/sda/hf/MVG/Base/MeshFleet/protocol5_runs/manual_2gpu/evaluation \
  --config configs/a6000_2gpu.yaml \
  --device cuda:0
```

Evaluation uses independent `eval_70` and `eval_90` camera-manifold entries.
Conditioning views are recorded only as provenance; evaluation runs under
`torch.no_grad()` and performs no state update. Each manifold directory
contains `metrics.json`, `per_view_metrics.pt`, and `render_manifest.json`.

### Step 7: export TRELLIS, VGGT, Gaussian, and mesh assets

```bash
./scripts/extract_assets.sh \
  --reconstruction "$RECONSTRUCTION" \
  --checkpoint "$CHECKPOINT" \
  --output-root /mnt/sda/hf/MVG/Base/MeshFleet/protocol5_runs/manual_2gpu/outputs \
  --config configs/a6000_2gpu.yaml \
  --device cuda:0 \
  --mesh-threshold 12.5668
```

The UID output directory contains normalized and raw-coordinate assets,
TRELLIS feature/structure projections, VGGT depth/point/normal tensors,
Gaussian means/covariances/colors/opacities, a deterministic tetrahedral mesh,
the terminal contact state, and a provenance manifest.

### Step 8: run the one-command acceptance pipeline

This is the recommended demonstration because it performs all stages and
writes one machine-readable report:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
python -m torch.distributed.run --standalone --nproc-per-node=2 \
  -m second_jet_contact_measure.runtime.validate_end_to_end \
  --config configs/a6000_2gpu.yaml \
  --run-root /mnt/sda/hf/MVG/Base/MeshFleet/protocol5_runs/tutorial_e2e \
  --report diagnostics/tutorial_e2e.json
```

Repeat with `a6000_3gpu.yaml`/three processes and
`a6000_4gpu.yaml`/four processes to reproduce the complete topology gate.
Success requires `status: passed`, `final_state: RUN_COMPLETE`, a strict resume
report, measured PSNR/SSIM/LPIPS, and a non-empty extracted mesh.

### Step 9: run release validation and benchmarks

```bash
python -m second_jet_contact_measure.tools.validate_protocol5 \
  --full \
  --output diagnostics/protocol5_validation_manual.json

python -m second_jet_contact_measure.tools.validate_checkpoint_reshard \
  --output diagnostics/protocol5_reshard_validation_manual.json
```

The reshard gate covers 2→3, 3→4, and 4→2 spatial-owner transitions using only
checkpoint slices intersecting each new owner’s global lattice bounds.

## Architecture

```text
MeshFleet artifacts
  ├─ 150-view full/evaluation bank
  ├─ 24-view conditioning bank
  ├─ cameras and bounding boxes
  ├─ sparse feature/latent archives
  └─ optional voxels
          │
          ▼
Protocol 1: tolerant loading + strict masks
  ├─ independent camera manifolds
  ├─ shared xi-space bounding-box metric
  ├─ rays, second image jets, VGGT geometry
  └─ contact quadrature and sparse anchors
          │
          ▼
Protocol 2: contact moments + tensor ring
  └─ c = (Gx, Gn, GB, Ga)
          │
          ▼
Protocol 3: E(c), J(c), M(c), A(c)=J(c)-M(c)
  └─ implicit Gonzalez step F(c_next, c_current)=0
          │
          ▼
Protocol 4: (g_x, g_v) process mesh
  ├─ spatially sharded Gx
  ├─ view-sharded conditioning tensors
  ├─ replicated/synchronized Gn, GB, Ga
  ├─ x→y→z width-2 halo gather
  ├─ z*→y*→x* halo adjoint
  └─ distributed Newton–GMRES and checkpoints
          │
          ▼
Protocol 5: deterministic production lifecycle
  ├─ implicit-adjoint training + direct AdamW
  ├─ collective two-phase update commit
  ├─ atomic zero-redundancy checkpoints + resharding
  ├─ independent evaluation manifolds + PSNR/SSIM/LPIPS
  └─ TRELLIS/VGGT/Gaussian/mesh asset export
```

### State layout

The Protocol 2/3 state is never concatenated in production:

```text
Gx : [B, Z, Y, X, R1_pad]
Gn : [B, N_normal, R1_pad, R2_pad]
GB : [B, N_curvature, R2_pad, R3_pad]
Ga : [B, N_appearance, R3_pad]
```

The default logical ranks are `(16, 16, 16)`, already aligned to the padded
physical rank. In Protocol 4, `Gx` is spatially sharded while `Gn`, `GB`, and
`Ga` are synchronized replicas.

### Process meshes

The included configurations use:

| GPUs | Spatial size \(G_x\) | View size \(G_v\) | Purpose |
|---:|---:|---:|---|
| 2 | 2 | 1 | spatial decomposition |
| 3 | 3 | 1 | uneven/non-power-of-two decomposition |
| 4 | 2 | 2 | spatial and conditioning-view decomposition |

Linear rank is `rank = g_x * G_v + g_v`. Conditioning views are partitioned
over `g_v`; evaluation views do not update reconstruction state.

## Repository layout

```text
anchors/       Sparse feature and structure anchors
basis/         B-spline, normal, curvature, and appearance bases
bridges/       Offline TRELLIS and VGGT integration
config/        Typed Protocol 1–5 configuration
configs/       A6000/A100 distributed launch configurations
contact/       Contact features, reliability, and moments
contracts/     Persisted public contracts for Protocols 1–5
data/          Manifest, tolerant loaders, images, transforms, archives
distributed/   Process mesh, halos, routing, reductions, distributed solver
energy/        Protocol 3 energy components and derivatives
geometry/      Cameras, charts, rays, image/point jets, curvature
kernels/       CUDA extension sources and compiled extension
metriplectic/  J, M, and A matrix-free operators
runtime/       Distributed engine, training, evaluation, resume, extraction
scripts/       Complete torchrun launch scripts
solver/        Gonzalez, residual actions, GMRES, Newton, implicit adjoint
tensor_ring/   Layout, initialization, contractions, and Jacobians
tests/         Single-GPU and architecture tests
tools/         Validators and benchmarks
diagnostics/   Persisted validation and performance reports
```

## 1. Prerequisites

The verified development environment is:

- Native Linux
- Python 3.10 from the `trellis` Conda environment
- PyTorch 2.4.0 with CUDA 11.8
- CUDA toolkit 11.8 at `/usr/local/cuda-11.8`
- NVIDIA driver 550.67
- NCCL 2.20.5
- 2–4 NVIDIA RTX A6000 GPUs for complete local validation

Production configurations target 2–4 NVIDIA A100 80GB GPUs. A100 throughput
has not been measured in this repository.

Verify the machine:

```bash
nvidia-smi
/mnt/sda/hf/miniconda3/envs/trellis/bin/python - <<'PY'
import torch

print("torch:", torch.__version__)
print("torch CUDA:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
print("NCCL:", torch.cuda.nccl.version())
for index in range(torch.cuda.device_count()):
    print(index, torch.cuda.get_device_name(index), torch.cuda.get_device_capability(index))
PY
```

Expected A6000 capability is `(8, 6)`. A100 capability is `(8, 0)`.

## 2. Enter the environment

```bash
cd /mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate trellis

export PYTHONPATH=/mnt/sda/hf/MVG/Base/MeshFleet${PYTHONPATH:+:$PYTHONPATH}
export CUDA_HOME=/usr/local/cuda-11.8
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
export HF_HUB_OFFLINE=1
```

Confirm that the required interpreter is active:

```bash
which python
```

Expected:

```text
/mnt/sda/hf/miniconda3/envs/trellis/bin/python
```

## 3. Verify local paths and data

Default roots are defined in `config/paths.py`:

```text
TRELLIS     /mnt/sda/hf/MVG/Base/TRELLIS
VGGT        /mnt/sda/hf/MVG/Base/vggt
MeshFleet   /mnt/sda/hf/MVG/Base/MeshFleet
Dataset     /mnt/sda/hf/MVG/Base/dataset/c9028d206944a33af776f1b6967a6d82af385e97
Engine      /mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure
```

Inspect them:

```bash
python tools/inspect_environment.py
python tools/inspect_artifacts.py
```

The physical dataset is expected to expose directories equivalent to:

```text
features/
ss_latents/
renders/<uid>/
renders_cond/<uid>/
mesh_normalized/<uid>/bounding_box.json
voxels/
```

Missing PNG, NPZ, JSON, or optional voxel artifacts are supported. The loader
keeps every manifest UID, fills missing tensors with zeros (identity for
cameras/charts), and sets the corresponding validity mask to `False`.
Downstream code must always honor these masks.

To override paths, set one or more environment variables:

```bash
export SJCM_DATASET_ROOT=/mnt/sda/hf/MVG/Base/dataset/c9028d206944a33af776f1b6967a6d82af385e97
export SJCM_TRELLIS_ROOT=/mnt/sda/hf/MVG/Base/TRELLIS
export SJCM_VGGT_ROOT=/mnt/sda/hf/MVG/Base/vggt
export SJCM_MESHFLEET_ROOT=/mnt/sda/hf/MVG/Base/MeshFleet
export SJCM_ENGINE_ROOT=/mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure
export SJCM_TRELLIS_INFERENCE_ENTRY=/mnt/sda/hf/MVG/Base/TRELLIS/app.py
export SJCM_VGGT_INFERENCE_ENTRY=/mnt/sda/hf/MVG/Base/vggt/demo_gradio.py
```

## 4. Build the CUDA extension

Build in place:

```bash
MAX_JOBS=8 python setup.py build_ext --inplace
```

The build emits:

```text
kernels/_C.cpython-310-x86_64-linux-gnu.so
```

Verify that both production and development cubins are embedded:

```bash
cuobjdump --list-elf kernels/_C.cpython-310-x86_64-linux-gnu.so \
  | grep -E 'sm_80|sm_86'
```

Expected entries include `image_jets_cuda` and `ray_lift_cuda` for both
`sm_80` and `sm_86`.

Build the wheel:

```bash
python setup.py bdist_wheel
```

The current artifact is:

```text
dist/second_jet_contact_measure-0.5.0-cp310-cp310-linux_x86_64.whl
```

You can install it into another compatible Python 3.10 environment with:

```bash
python -m pip install \
  dist/second_jet_contact_measure-0.5.0-cp310-cp310-linux_x86_64.whl
```

## 5. Verify the sealed state

The ledger is `EXECUTION_STATE.json`. The following read-only check validates
the lifecycle, all tracked source hashes, and all five contracts:

```bash
python - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path(".")
state = json.loads((root / "EXECUTION_STATE.json").read_text())

assert state["completed_protocols"] == [1, 2, 3, 4, 5]
assert state["active_protocol"] is None
assert state["awaiting_command"] is None
assert state["system_status"] == "complete"

for relative, expected in state["source_hashes"].items():
    observed = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    assert observed == expected, relative

for number in range(1, 6):
    record = state["interface_contracts"][f"protocol{number}"]
    observed = hashlib.sha256(Path(record["path"]).read_bytes()).hexdigest()
    assert observed == record["sha256"], number

print("ledger, source hashes, and five contracts: valid")
PY
```

`README.md` is operational documentation and is intentionally outside the
sealed protocol source-hash set.

## 6. Run the full test suite

Use a lightly loaded GPU:

```bash
CUDA_VISIBLE_DEVICES=1 python -m pytest -q
```

The accepted Protocol 5 build reports:

```text
114 passed
```

Run only Protocol 4 unit tests:

```bash
CUDA_VISIBLE_DEVICES=1 python -m pytest -q \
  tests/test_protocol4_topology.py \
  tests/test_protocol4_runtime.py
```

## 7. Validate Protocols 1–3 independently

Protocol 1:

```bash
CUDA_VISIBLE_DEVICES=1 python tools/validate_protocol1.py \
  --output diagnostics/protocol1_validation_manual.json
```

Protocol 2:

```bash
CUDA_VISIBLE_DEVICES=1 python tools/validate_protocol2.py \
  --output diagnostics/protocol2_validation_manual.json
```

Protocol 3:

```bash
CUDA_VISIBLE_DEVICES=1 python tools/validate_protocol3.py \
  --output diagnostics/protocol3_validation_manual.json
```

Each command exits nonzero if its numerical gates fail.

## 8. Run the physical one-UID full algorithm

This is the simplest command that exercises the algorithmic
Protocol 1 → 2 → 3 → 4 path against a real retained UID:

```bash
CUDA_VISIBLE_DEVICES=1 python tools/validate_full_pipeline.py
```

It performs:

1. Artifact-schema discovery and the 1,357-UID tolerant manifest build.
2. Feature archive and normalized bounding-box loading.
3. Deterministic tensor-ring initialization.
4. A Protocol 3 implicit Gonzalez step.
5. Energy monotonicity and convergence checks.
6. Protocol 4 spatial partitioning and exact reconstruction from shards.

The report is written to:

```text
diagnostics/protocol4_full_pipeline.json
```

Expected essential fields:

```json
{
  "status": "passed",
  "active_uid_count": 1357,
  "protocol3_converged": true,
  "protocol3_energy_monotone": true,
  "protocol4_reshard_error": 0.0
}
```

This validation uses a compact `4×4×4` tensor-ring lattice so it can serve as a
fast deterministic integration gate.

## 9. Run complete 2/3/4-GPU distributed validation

Make sure all four A6000s are available, then run:

```bash
python tools/validate_protocol4.py --devices 0,1,2,3
```

The tool sequentially launches:

1. A 2-GPU spatial run that writes a canonical checkpoint.
2. A 3-GPU uneven spatial run that loads and reshards the 2-GPU checkpoint.
3. A 4-GPU `G_x=2, G_v=2` run that exercises both mesh dimensions.

It validates:

- process groups and rank mapping;
- exact ownership and uneven decomposition;
- width-two value, edge, and corner halos;
- the reverse halo adjoint identity;
- stable tensor-only contact routing;
- conditioning-view sufficient-statistic reduction;
- synchronized replicated cores;
- one-rank/multi-rank energy and first-variation parity;
- distributed \(F_+v\);
- distributed GMRES and synchronized Newton;
- implicit-step parity and view-replica equality;
- communication byte accounting and CUDA-only transport;
- checkpoint save/load and 2→3 GPU resharding.

Generated reports:

```text
diagnostics/protocol4_2gpu_validation.json
diagnostics/protocol4_3gpu_validation.json
diagnostics/protocol4_4gpu_validation.json
diagnostics/protocol4_validation.json
diagnostics/protocol4_reshard_checkpoint.pt
```

Important acceptance bounds:

```text
distributed relative parity < 1e-5
halo adjoint residual       < 1e-6
```

## 10. Record the distributed A6000 benchmark

Run Protocol 4 validation first because the benchmark aggregates those physical
reports:

```bash
python tools/validate_protocol4.py --devices 0,1,2,3
python tools/benchmark_distributed.py
```

Output:

```text
diagnostics/protocol4_a6000_benchmark.json
```

The report records, for 2, 3, and 4 GPUs:

- state and contact bytes per reporting rank;
- halo, route, view-reduction, and global-core bytes;
- halo, routing, and reduction latency;
- interior and boundary compute time;
- observed communication overlap;
- Newton and GMRES time;
- peak CUDA memory;
- step throughput.

These are validation-scale measurements, not application-training throughput.

Protocol-specific benchmarks are also available:

```bash
CUDA_VISIBLE_DEVICES=1 python tools/benchmark_protocol1.py
CUDA_VISIBLE_DEVICES=1 python tools/benchmark_protocol2.py --queries 4096
CUDA_VISIBLE_DEVICES=1 python tools/benchmark_protocol3.py --lattice-size 8
```

## 11. Launch the distributed runtime directly

The scripts forward additional arguments to `runtime.launch`.

### Two A6000s

```bash
CUDA_VISIBLE_DEVICES=1,2 ./scripts/run_a6000_2gpu.sh --mode validate
```

### Three A6000s

```bash
CUDA_VISIBLE_DEVICES=1,2,3 ./scripts/run_a6000_3gpu.sh --mode validate
```

### Four A6000s

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 ./scripts/run_a6000_4gpu.sh --mode validate
```

Rank zero prints JSON similar to:

```json
{
  "energy": 144508416.0,
  "halo_bytes": 610304.0,
  "peak_cuda_bytes": 37086720.0,
  "step_seconds": 0.36
}
```

The runtime modes are:

```text
validate  distributed execution health step
infer     same current distributed state step
train     same current distributed state step
evaluate  read-only view-shard accounting; no state update
```

For the complete numerical solver and physical artifact gates, use Sections
8–10 rather than interpreting `--mode train` as an epoch trainer.

## 12. Save and resume checkpoints

Checkpoint metadata includes all five protocol identities, process-mesh
metadata, the execution-ledger hash, and all five contract hashes. Raw halo
buffers are not serialized.

Write a checkpoint on two GPUs:

```bash
mkdir -p checkpoints

CUDA_VISIBLE_DEVICES=1,2 ./scripts/run_a6000_2gpu.sh \
  --mode infer \
  --checkpoint-output "$(pwd)/checkpoints/run.pt"
```

Resume on the same process grid:

```bash
CUDA_VISIBLE_DEVICES=1,2 ./scripts/run_a6000_2gpu.sh \
  --mode infer \
  --resume "$(pwd)/checkpoints/run.pt"
```

Reshard the same checkpoint onto three GPUs:

```bash
CUDA_VISIBLE_DEVICES=1,2,3 ./scripts/run_a6000_3gpu.sh \
  --mode infer \
  --resume "$(pwd)/checkpoints/run.pt"
```

The canonical checkpoint stores the full spatial core only on disk. Loading
recomputes ownership bounds and sends each new shard directly to its owner.
Process-local halo buffers are freshly preallocated.

Use an absolute checkpoint path when jobs may have different working
directories.

## 13. Run evaluation-only mode

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 ./scripts/run_a6000_4gpu.sh --mode evaluate
```

Evaluation mode returns the local conditioning-view count and:

```json
{"state_updates": 0.0}
```

Full/evaluation views remain outside reconstruction-state updates by contract.

## 14. A100 deployment

The A100 scripts use the same source implementation and checkpoint schema:

```bash
CUDA_VISIBLE_DEVICES=0,1 ./scripts/run_a100_2gpu.sh --mode infer
CUDA_VISIBLE_DEVICES=0,1,2 ./scripts/run_a100_3gpu.sh --mode infer
CUDA_VISIBLE_DEVICES=0,1,2,3 ./scripts/run_a100_4gpu.sh --mode infer
```

Before production use:

1. Install the Python 3.10 wheel in an environment with compatible PyTorch and
   NCCL.
2. Confirm the wheel contains `sm_80` cubins.
3. Update absolute root paths if the production filesystem differs.
4. Review `batch_size`, `memory_budget_gib`, process-grid choice, and
   `kernel_tuning` in `configs/a100_*gpu.yaml`.
5. Run the full test/validation gates on the A100 host.

Do not compare the A6000 validation-scale throughput numbers with A100
application throughput. No A100 benchmark is recorded.

## 15. Configuration reference

The `.yaml` files are JSON-compatible YAML and are parsed with Python’s
`json` module.

Protocol 5 resource fields are:

```json
{
  "auto_tune_memory": true,
  "memory_target_fraction": 0.9,
  "memory_reserve_gib": 4.0,
  "batch_size": 1,
  "max_batch_size": 256,
  "view_microbatch": 8,
  "max_view_microbatch": 150,
  "extraction_spatial_tile": 64,
  "max_extraction_spatial_tile": 4096,
  "estimated_training_bytes_per_sample": 268435456,
  "estimated_evaluation_bytes_per_view": 67108864,
  "estimated_extraction_bytes_per_point": 1048576
}
```

The configured `batch_size`, `view_microbatch`, and
`extraction_spatial_tile` are lower bounds. Their `max_*` values are validated
ceilings. Stage estimates are deliberately conservative and should be
calibrated from the persisted peak-memory reports when lattice, resolution,
basis dimensions, or solver restart length changes materially.

```json
{
  "world_size": 4,
  "spatial_size": 2,
  "view_size": 2,
  "lattice_shape": [32, 32, 32],
  "conditioning_views": 24,
  "halo_width": 2,
  "backend": "nccl",
  "batch_size": 1,
  "memory_budget_gib": 44,
  "checkpoint_root": "checkpoints",
  "kernel_tuning": "sm86"
}
```

Rules:

- `world_size` must be 2, 3, or 4.
- `spatial_size * view_size == world_size`.
- `halo_width` must remain 2.
- `backend` must remain `nccl`.
- `conditioning_views` describes only the conditioning manifold.
- The `torchrun --nproc-per-node` value must match `world_size`.

To create a custom configuration, copy the closest file and change only
deployment parameters. Do not change equations, tensor contracts, sparse
ordering, or communication semantics between GPU families.

## 16. Programmatic Protocol 3 step

The following example exercises the public structured-state, energy, operator,
and implicit solver APIs on one CUDA device:

```python
import torch

from second_jet_contact_measure.energy.total import EnergyWeights, TotalEnergy
from second_jet_contact_measure.metriplectic.operator import (
    MetriplecticOperator,
    OperatorConfig,
)
from second_jet_contact_measure.solver.implicit_step import implicit_step
from second_jet_contact_measure.solver.newton import NewtonOptions
from second_jet_contact_measure.solver.structured_state import StructuredState
from second_jet_contact_measure.tensor_ring.layout import TensorRingLayout

device = torch.device("cuda:0")
generator = torch.Generator(device="cpu").manual_seed(123)

layout = TensorRingLayout(
    batch_size=1,
    lattice_shape=(4, 4, 4),
    normal_dimension=3,
    curvature_dimension=3,
    appearance_dimension=3,
    ranks=(2, 2, 2),
)

state = StructuredState(
    layout,
    *[
        (0.03 * torch.randn(shape, generator=generator)).to(device)
        for shape in layout.core_shapes.values()
    ],
).masked()

energy = TotalEnergy(
    EnergyWeights(
        observation=0.0,
        gauss_codazzi=2.0e-3,
        metric=1.0e-3,
        curvature=2.0e-3,
        appearance=2.0e-3,
        feature_anchor=0.0,
        structure_anchor=0.0,
        hamiltonian=1.0e-2,
    )
)

operator = MetriplecticOperator(
    OperatorConfig(
        skew_scale=0.08,
        lower_scale=0.04,
        diagonal_raw=-0.5,
        epsilon_l=1.0e-3,
        epsilon_m=1.0e-4,
    )
)

result = implicit_step(
    state,
    time_step=0.01,
    energy=energy,
    operator=operator,
    options=NewtonOptions(
        tolerance=1.0e-6,
        max_iterations=6,
        gmres_tolerance=1.0e-5,
        gmres_restart=10,
        gmres_max_iterations=40,
    ),
)

print("converged:", result.converged)
print("residual:", result.residual_norm)
print("energy before:", result.energy_before)
print("energy after:", result.energy_after)
print("chain defect:", result.chain_defect)
```

For differentiable application code, use
`solver.autograd_step.implicit_step_autograd`. Its backward pass solves the
matrix-free implicit adjoint and does not retain or differentiate through the
Newton/GMRES iteration trace.

## 17. Public contracts and validity masks

Read the contracts before integrating another consumer:

```text
contracts/protocol1_contract.json
contracts/protocol2_contract.json
contracts/protocol3_contract.json
contracts/protocol4_contract.json
contracts/protocol5_contract.json
```

Protocol 1 exposes separate masks for full/conditioning images, cameras, and
geometry, plus bounding-box, affine, feature, structured-latent, voxel, and
contact validity. A zero-filled tensor is not evidence of a valid artifact;
the associated mask is authoritative.

Protocol 4 requires:

- CUDA-resident, base-contiguous communication buffers;
- `storage_offset == 0`;
- unit stride in the padded rank dimension;
- identical collective order on every rank;
- no CPU relay or Python object collective;
- no standard DDP wrapper around spatial `Gx`.

## 18. Diagnostics and expected artifacts

Key persisted outputs:

| File | Meaning |
|---|---|
| `EXECUTION_STATE.json` | lifecycle, hashes, builds, tests, performance |
| `diagnostics/protocol3_validation.json` | local solver numerical gates |
| `diagnostics/protocol3_a6000_benchmark.json` | implicit forward/backward timing |
| `diagnostics/protocol4_validation.json` | combined 2/3/4-GPU results |
| `diagnostics/protocol4_*gpu_validation.json` | per-world-size measurements |
| `diagnostics/protocol4_a6000_benchmark.json` | distributed performance summary |
| `diagnostics/protocol4_full_pipeline.json` | physical one-UID integration |
| `contracts/protocol4_contract.json` | distributed public interface |
| `diagnostics/protocol5_validation.json` | complete Protocol 5 regression suite |
| `diagnostics/protocol5_multigpu_validation.json` | physical 2/3/4-GPU end-to-end runs |
| `diagnostics/protocol5_reshard_validation.json` | exact 2→3→4→2 slice-only restore |
| `diagnostics/protocol5_a6000_*_benchmark.json` | measured training/evaluation/extraction |
| `diagnostics/protocol5_a100_audit.json` | configuration-only A100 migration audit |
| `contracts/protocol5_contract.json` | orchestration/training/evaluation/extraction contract |

## 19. Troubleshooting

### `ModuleNotFoundError: second_jet_contact_measure`

Run from the engine root and set:

```bash
export PYTHONPATH=/mnt/sda/hf/MVG/Base/MeshFleet${PYTHONPATH:+:$PYTHONPATH}
```

### Wrong Python or `torchrun`

The scripts intentionally invoke:

```text
/mnt/sda/hf/miniconda3/envs/trellis/bin/python
```

If the repository is moved, update the script interpreter path or invoke:

```bash
/path/to/trellis/bin/python -m torch.distributed.run ...
```

### World-size mismatch

The selected script, `--nproc-per-node`, `CUDA_VISIBLE_DEVICES`, and config
`world_size` must agree.

### NCCL hangs

Check:

```bash
nvidia-smi topo -m
export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL
```

Then rerun the smallest failing configuration. Do not add rank-local branches
around collectives; all ranks must execute them in the same order.

### CUDA out of memory

Use an idle GPU set, lower `batch_size`, and verify no unrelated process holds
memory:

```bash
nvidia-smi
```

Communication buffers are allocated once by `DistributedEngine.create`.

### Missing artifact

Missing files are expected to produce zeros/identities and a false validity
mask. If a missing artifact raises `FileNotFoundError`, identify the call path:
it is bypassing the tolerant Protocol 1 loader.

### Build cannot find CUDA

```bash
export CUDA_HOME=/usr/local/cuda-11.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
```

Then rebuild the extension in place.

### Checkpoint will not load

Confirm:

- it was written by checkpoint schema version 5;
- all five contract hashes are present;
- the lattice shape and padded rank are compatible;
- every rank can see the same absolute checkpoint path.

## 20. Recommended complete run sequence

From a clean shell:

```bash
cd /mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate trellis

export PYTHONPATH=/mnt/sda/hf/MVG/Base/MeshFleet${PYTHONPATH:+:$PYTHONPATH}
export CUDA_HOME=/usr/local/cuda-11.8
export TORCH_CUDA_ARCH_LIST="8.0;8.6"
export HF_HUB_OFFLINE=1

MAX_JOBS=8 python setup.py build_ext --inplace

CUDA_VISIBLE_DEVICES=1 python -m pytest -q
CUDA_VISIBLE_DEVICES=1 python tools/validate_protocol1.py
CUDA_VISIBLE_DEVICES=1 python tools/validate_protocol2.py
CUDA_VISIBLE_DEVICES=1 python tools/validate_protocol3.py
CUDA_VISIBLE_DEVICES=1 python tools/validate_full_pipeline.py

python tools/validate_protocol4.py --devices 0,1,2,3
python tools/benchmark_distributed.py

CUDA_VISIBLE_DEVICES=0,1,2,3 \
  ./scripts/run_a6000_4gpu.sh --mode evaluate
```

Completion criteria:

```text
pytest:                         all tests pass
Protocol 1/2/3 validators:      passed/complete
full physical UID pipeline:     passed
2/3/4-GPU validation:           passed
distributed parity:             < 1e-5
halo adjoint residual:          < 1e-6
checkpoint reshard error:       0
```
