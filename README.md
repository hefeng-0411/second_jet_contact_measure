# Second-Jet Contact Measure

This package trains and evaluates a geometry-first 3D reconstruction system over
MeshFleet artifacts. Its production path combines tolerant manifold ingestion,
tensor-ring initialization, metriplectic implicit evolution, a matrix-free
implicit adjoint, direct NCCL sharding, long-horizon AdamW optimization,
commit-aware EMA, asynchronous validation, and TRELLIS/VGGT/Gaussian/mesh
export.

The shortest complete workflow is:

```text
choose CUDA devices → build/test → launch finite or unbounded training
→ monitor atomic checkpoints → resume if needed → evaluate promoted EMA
→ export final assets
```

## 1. Architecture at a glance

For a UID `u`, the numerical trajectory is:

```text
physical artifacts
  → P1 tolerant loading and normalized metric chart
  → P2 tensor-ring contact state
  → P3 implicit metriplectic Newton–GMRES evolution
  → P4 spatial/view sharding and NCCL communication
  → implicit adjoint
  → globally validated AdamW commit
  → EMA, scheduler, checkpoint, and asynchronous validation
```

The principal invariants are:

- all 1,357 discovered UIDs remain in the deterministic global stream;
- missing PNG, JSON, or NPZ slots become zeros (identity cameras for missing
  cameras) with an explicit false validity mask;
- the 150-view full bank and 24-view conditioning bank are independent camera
  manifolds and are never joined by index overlap;
- both camera manifolds use the same anisotropic bounding-box `xi` chart and
  pullback metric;
- only a globally finite optimizer proposal advances the parameters, stream,
  EMA, or learning-rate schedule;
- checkpoints are immutable directories written by `fsync` plus atomic rename;
- evaluation and extraction use EMA parameters by default.

## 2. Fixed local paths

The checked development layout is:

```text
TRELLIS_ROOT  /mnt/sda/hf/MVG/Base/TRELLIS
VGGT_ROOT     /mnt/sda/hf/MVG/Base/vggt
MESHFLEET     /mnt/sda/hf/MVG/Base/MeshFleet
ENGINE_ROOT   /mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure
DATASET_ROOT  /mnt/sda/hf/MVG/Base/dataset/c9028d206944a33af776f1b6967a6d82af385e97
```

`PathConfig` resolves the dataset snapshot/symlink to its physical root. Override
a path only when the installation genuinely differs, using variables such as
`SJCM_DATASET_ROOT` and `SJCM_TRELLIS_ROOT`.

## 3. Enter the environment

Start in the parent package directory so `python -m
second_jet_contact_measure...` imports correctly:

```bash
cd /mnt/sda/hf/MVG/Base/MeshFleet
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate trellis

# Some host shells place /usr/bin ahead of the activated environment.
export PATH="${CONDA_PREFIX}/bin:${PATH}"
hash -r

export PYTHONPATH=/mnt/sda/hf/MVG/Base/MeshFleet${PYTHONPATH:+:$PYTHONPATH}
export CUDA_HOME=/usr/local/cuda-11.8
export TORCH_CUDA_ARCH_LIST="8.0;8.6"

which python
python -c 'import torch; print(torch.__version__, torch.version.cuda)'
```

The expected Python executable is
`/mnt/sda/hf/miniconda3/envs/trellis/bin/python`.

## 4. Select GPUs explicitly

You control both the number and physical order of devices. Examples:

```bash
export CUDA_VISIBLE_DEVICES=0,1
# or
export CUDA_VISIBLE_DEVICES=1,2,3
# or
export CUDA_VISIBLE_DEVICES=0,1,2,3
```

Logical rank 0 is the first listed device. The long-horizon launcher verifies
that the visible count matches the selected 2/3/4-GPU profile. Inspect the
selection before launching:

```bash
nvidia-smi --query-gpu=index,uuid,name,memory.total,memory.free --format=csv
nvidia-smi topo -m
```

## 5. Build the CUDA extension

The extension contains explicit `sm_80` and `sm_86` targets for A100 and RTX
A6000:

```bash
cd /mnt/sda/hf/MVG/Base/MeshFleet/second_jet_contact_measure
MAX_JOBS=8 python setup.py build_ext --inplace
```

To inspect the resulting architectures:

```bash
cuobjdump --list-elf kernels/_C*.so
```

## 6. Run verification before training

```bash
cd /mnt/sda/hf/MVG/Base/MeshFleet
CUDA_VISIBLE_DEVICES=0 python -m pytest -q
python -m compileall second_jet_contact_measure
```

The suite includes tensor layouts, independent camera manifolds, CUDA parity,
implicit-solver and adjoint checks, energy laws, distributed operations,
atomic checkpointing, EMA, scheduling, OOM rollback, bounded validation, and
10/100/1,000-update exact-resume endurance.

## 7. Understand the run profiles

Profiles live under `second_jet_contact_measure/configs/protocol7/`:

```text
a6000_2gpu_long.yaml       a100_2gpu_long.yaml
a6000_3gpu_long.yaml       a100_3gpu_long.yaml
a6000_4gpu_long.yaml       a100_4gpu_long.yaml
a6000_unbounded.yaml       a100_unbounded.yaml
```

Finite profiles default to 50,000 committed optimizer steps. Unbounded profiles
use `max_steps=-1` and continue until a signal or their conservative,
multi-metric convergence gate fires. A one- or two-step run is accepted only
when `mode` is explicitly `smoke_test`.

Before a new run, copy the closest profile and give it a unique `run_id`:

```bash
cp second_jet_contact_measure/configs/protocol7/a6000_2gpu_long.yaml \
   /tmp/my_2gpu_long.yaml
```

The files are JSON-compatible YAML. Edit `/tmp/my_2gpu_long.yaml` and change at
least `run_id`; do not reuse a run directory containing committed checkpoints.

## 8. Launch finite long-horizon training

Choose the script matching `CUDA_VISIBLE_DEVICES`.

RTX A6000:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  ./second_jet_contact_measure/scripts/train_long_a6000_2gpu.sh

CUDA_VISIBLE_DEVICES=0,1,2 \
  ./second_jet_contact_measure/scripts/train_long_a6000_3gpu.sh

CUDA_VISIBLE_DEVICES=0,1,2,3 \
  ./second_jet_contact_measure/scripts/train_long_a6000_4gpu.sh
```

A100 80GB:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  ./second_jet_contact_measure/scripts/train_long_a100_2gpu.sh

CUDA_VISIBLE_DEVICES=0,1,2 \
  ./second_jet_contact_measure/scripts/train_long_a100_3gpu.sh

CUDA_VISIBLE_DEVICES=0,1,2,3 \
  ./second_jet_contact_measure/scripts/train_long_a100_4gpu.sh
```

The hardware profile and launcher must match. In particular, do not use a
`train_long_a6000_*gpu.sh` launcher on A100/A800 hardware. Startup validates
the visible device names and compute capability before allocating the
distributed engine. A100/A800 profiles start conservatively at timestep
`0.01`, can grow to `0.02` after inexpensive energy-law-valid solves, and can
shrink to `0.001` when Newton–GMRES rejects a step.

The equivalent explicit command is:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  -m second_jet_contact_measure.runtime.train_long_horizon \
  --config second_jet_contact_measure/configs/protocol7/a6000_2gpu_long.yaml
```

## 9. Launch an unbounded run

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  ./second_jet_contact_measure/scripts/train_long_a6000_unbounded.sh
```

or on A100:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  ./second_jet_contact_measure/scripts/train_long_a100_unbounded.sh
```

Unbounded does not mean uncontrolled. It retains a minimum training horizon,
windowed stationarity tests, asset-gated validation, patience, and an external
termination path.

## 10. What the trainer optimizes

Each committed step consumes the next globally shared UID batch. Epoch `e`
uses a deterministic `Hash64(seed,e)` permutation of the sorted complete UID
manifest. A terminal batch is not padded with duplicate UIDs. Every rank derives
the same descriptor, and the cursor advances only after an optimizer commit.

The optimization stack uses:

- direct FP32 AdamW masters and global gradient clipping;
- gradient-scale-balanced parameter groups for spatial, normal, curvature, and
  appearance initialization maps;
- linear precision warmup;
- cosine annealing with warm restarts and decayed restart peaks;
- a smoothed secant/Lipschitz learning-rate ceiling;
- commit-aware power-law EMA;
- gauge alignment before tensor-ring EMA and logarithmic updates for existing
  SO(3)/SE(3) values;
- exact implicit differentiation through Newton–GMRES evolution;
- immutable EMA snapshots for validation;
- promoted checkpoints selected from energy, PSNR, SSIM, LPIPS, geometry, and
  final-asset validity.

These mechanisms match widely used modern large generative/reconstruction
practice while retaining this architecture's discrete energy and metric
constraints. “Surpassing” another model is an empirical claim: establish it
with the same dataset split, camera manifolds, metric weights, and compute
budget rather than inferring it from optimizer features alone.

## 11. Dynamic VRAM calibration

At startup the trainer records logical device IDs, visible tokens, UUIDs, PCI
bus IDs, compute capability, free memory, and total memory. Usable memory is:

```text
free memory - max(absolute reserve, configured reserve fraction × total memory)
```

The online empirical search measures complete training steps and expands the
object batch, view microbatch, contact chunk, prefetch depth, accumulation
profile, and solver workspace within configured bounds. It records throughput
and peak allocation for every candidate, and selects the highest productive
throughput that stays below the safety ceiling. It never creates padding solely
to inflate a memory-utilization number.

The calibration record is written to:

```text
runs/<run_id>/capacity_history.json
```

Watch memory and utilization during calibration:

```bash
watch -n 1 nvidia-smi
```

If any rank raises CUDA OOM, all ranks reject the attempt, restore parameters,
optimizer moments, EMA, scheduler, and the unchanged dataset head, then retry
the identical batch with a smaller workload. The fallback order is contact
chunk, view microbatch, more accumulation, object microbatch, prefetch depth,
then concurrent shared-GPU validation.

Implicit forward and adjoint failures use a separate numerical recovery path.
Complete-step failures also use a single typed rank consensus: OOM, recoverable
numerical/gradient rejection, or fatal infrastructure failure. Every rank rolls
back the same uncommitted snapshot and receives the originating rank diagnostics;
remote failures are never collapsed into an anonymous rank-rejected error.
The four-GPU A100/A800 launcher also retains per-rank torchrun output under
`runs/a100_4gpu_long/logs/torchrun/` and writes the latest structured attempt
diagnostic to `runs/a100_4gpu_long/logs/last_attempt_failure.json`.
Every rank first reaches a solver-outcome consensus; the uncommitted attempt is
rolled back, the timestep is halved within its configured bounds, and the same
global UID batch is retried. Parameters, optimizer moments, EMA, scheduler, and
the dataset cursor do not advance. Accepted and next timesteps plus retry counts
are recorded in `trajectory.jsonl`, and adaptive solver state is checkpointed.

## 12. Run outputs

For `run_id=my_run`, the primary files are:

```text
runs/my_run/
  run_state.json
  trajectory.jsonl
  capacity_history.json
  convergence_summary.json
  checkpoints/step_000000001000/
    manifest.json
    payload.pt
  promotions/
    latest.json
    best_energy.json
    best_psnr.json
    best_ssim.json
    best_lpips.json
    best_asset_valid.json
    best_apex.json
  validation/step_000000001000/result.json
  validation_assets/...
```

`run_state.json` is only a compact continuation record. Numerical continuation
state is in the immutable checkpoint payload. `trajectory.jsonl` records energy,
gradient/update norms, learning rate, EMA decay, solver residual, throughput,
and measured memory for every committed step.

Useful monitoring commands:

```bash
tail -f second_jet_contact_measure/runs/<run_id>/trajectory.jsonl
jq . second_jet_contact_measure/runs/<run_id>/run_state.json
jq . second_jet_contact_measure/runs/<run_id>/capacity_history.json
```

## 13. Graceful termination

Send `SIGTERM`, `SIGINT`, or `SIGHUP` to request a stop. The handler does not
mutate tensors. Training finishes the current safe boundary and writes the final
checkpoint before exiting:

```bash
kill -TERM <torchrun-pid>
```

For a scheduler such as Slurm, give the process enough signal grace time to
finish one implicit step and an atomic checkpoint rename.

## 14. Resume exactly

Choose the committed directory named in `run_state.json`:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
  ./second_jet_contact_measure/scripts/resume_long_horizon.sh \
  2 \
  second_jet_contact_measure/configs/protocol7/a6000_2gpu_long.yaml \
  second_jet_contact_measure/runs/a6000_2gpu_long/checkpoints/step_000000001000
```

Resume restores the next global batch, live parameters, AdamW moments, EMA,
scheduler phase and Lipschitz estimate, stream cursor, capacity profile, RNG
state, adaptive parameter groups, convergence stop state, and best-checkpoint
references. A `.tmp` directory is never resumable.

The configuration that controls parameter shapes and scheduler policy must
match the saved checkpoint. Ordinary code maintenance does not invalidate a
numerically compatible checkpoint; the integer schema version exists only for
real tensor-layout incompatibility.

## 15. Asynchronous validation and early stopping

At each validation interval, rank 0 queues an immutable EMA checkpoint. A
bounded worker uses the lowest-priority CUDA stream on the shared device while
training proceeds. When validation is slower than training, stale pending work
is coalesced so the queue cannot grow without bound.

Validation renders the independent `eval_70` and `eval_90` views and reports:

- exact pixel-weighted PSNR;
- exact 11×11 Gaussian-window SSIM;
- LPIPS with frozen local AlexNet weights;
- validation energy and implicit/ray consistency;
- camera and calibrated epipolar consistency;
- mesh and Gaussian-covariance validity;
- complete image/camera coverage and extraction success.

Early stopping is deliberately stricter than a single training-loss plateau.
It requires all metrics finite, complete evaluation coverage, valid final
assets, the minimum step count, a windowed stationary candidate, meaningful
Pareto improvement accounting, and the configured number of non-improving
eligible validations. Missing artifacts never count as convergence.

The trainer calls a point a `stationary_candidate`; it does not claim a global
optimum for this nonconvex problem.

## 16. Evaluate the promoted EMA checkpoint

Evaluate `best_apex` on both manifolds:

```bash
CUDA_VISIBLE_DEVICES=0 \
  ./second_jet_contact_measure/scripts/evaluate_best.sh \
  second_jet_contact_measure/runs/<run_id> best_apex
```

Equivalent module command:

```bash
CUDA_VISIBLE_DEVICES=0 python -m second_jet_contact_measure.runtime.evaluate_best \
  --run-root second_jet_contact_measure/runs/<run_id> \
  --promotion best_apex \
  --evaluation-manifolds eval_70 eval_90 \
  --output second_jet_contact_measure/runs/<run_id>/final_evaluation.json
```

To evaluate a specific immutable checkpoint, pass its directory as
`--promotion`.

LPIPS is offline. The default local files are:

```text
/mnt/sda/hf/.cache/torch/hub/checkpoints/alexnet-owt-7be5be79.pth
/mnt/sda/hf/miniconda3/envs/mvsplat/lib/python3.10/site-packages/lpips/weights/v0.1/alex.pth
```

## 17. Export final assets

```bash
CUDA_VISIBLE_DEVICES=0 \
  ./second_jet_contact_measure/scripts/extract_best.sh \
  second_jet_contact_measure/runs/<run_id> best_apex
```

Equivalent module command:

```bash
CUDA_VISIBLE_DEVICES=0 python -m second_jet_contact_measure.runtime.extract_best \
  --run-root second_jet_contact_measure/runs/<run_id> \
  --promotion best_apex \
  --output-root second_jet_contact_measure/outputs/<run_id>/best_apex \
  --export-trellis --export-vggt --export-gaussians --export-mesh
```

Per UID, extraction writes normalized and raw-coordinate outputs:

```text
normalized/trellis/       features, structured latents, sparse coordinates
normalized/vggt/          depth, point map, confidence, normals
normalized/gaussians/     tensor payload and PLY
normalized/mesh/          tensor payload and PLY
raw/vggt/                 raw-coordinate geometry
raw/gaussians/            raw-coordinate tensor payload and PLY
raw/mesh/                 raw-coordinate tensor payload and PLY
reconstruction_manifest.json
```

Gaussian covariances are required to remain positive definite. Mesh extraction
uses fixed marching tetrahedra with sub-voxel edge interpolation and checks
finite vertices, normals, and face indices.

## 18. Configuration reference

Important fields:

| Field | Meaning |
|---|---|
| `mode` | `smoke_test`, `finite_horizon`, or `unbounded_horizon` |
| `max_steps` | committed-step cap; `-1` only for unbounded mode |
| `world_size` | number of visible GPUs (2–4 in production) |
| `spatial_size`, `view_size` | direct process mesh; product equals world size |
| `lattice_shape` | established tensor-ring spatial capacity |
| `implicit_steps`, `time_step` | metriplectic trajectory count and initial timestep |
| `minimum_time_step`, `maximum_time_step` | energy-law-aware adaptive solver bounds |
| `solver_retry_limit` | synchronized retries before a genuine blocked run |
| `learning_rate`, `minimum_learning_rate` | AdamW schedule endpoints |
| `warmup_steps` | linear precision warmup |
| `cosine_cycle_steps` | first warm-restart cycle length |
| `ema_max_decay`, `ema_power`, `ema_offset` | power-law EMA ramp |
| `checkpoint_interval` | committed steps between immutable snapshots |
| `validation_interval` | committed steps between EMA validation requests |
| `object_batch_min/max` | empirical batch search bounds |
| `view_microbatch_min/max` | validation renderer bounds |
| `contact_chunk_min/max` | contact/extraction chunk bounds |
| `prefetch_min/max` | bounded look-ahead depth |
| `gradient_accumulation_min/max` | memory/throughput accumulation bounds |
| `solver_workspace_min/max_mib` | reusable linear-solver workspace bounds |
| `reserve_gib`, `reserve_fraction` | explicit CUDA safety reserve |
| `utilization_min/max` | productive peak-memory target band |
| `early_stopping_*` | minimum horizon, patience, and meaningful improvement |

Never change a mathematical-capacity field as an automatic OOM response. OOM
fallback changes workload scheduling only.

## 19. Missing-artifact behavior

Incomplete UIDs are intentionally retained. For a missing or unreadable slot:

- image tensors are zero;
- sparse feature/latent tensors have an empty span and false UID validity;
- absent camera transforms are identities with false camera validity;
- absent bounding boxes use an identity chart with false box validity;
- every derived ray/contact validity mask excludes the corresponding slot.

Training normalization uses valid counts clamped for numerical safety. A fully
masked sample contributes no observed data and cannot make validation coverage
complete.

## 20. Troubleshooting

### `python` resolves to `/usr/bin/python`

```bash
export PATH="${CONDA_PREFIX}/bin:${PATH}"
hash -r
which python
```

### `ModuleNotFoundError: second_jet_contact_measure`

Run from `/mnt/sda/hf/MVG/Base/MeshFleet` or export:

```bash
export PYTHONPATH=/mnt/sda/hf/MVG/Base/MeshFleet${PYTHONPATH:+:$PYTHONPATH}
```

### World-size mismatch

The number of comma-separated `CUDA_VISIBLE_DEVICES`, `torchrun
--nproc_per_node`, and the profile's `world_size` must be identical.

### CUDA OOM

Inspect `capacity_history.json`. Confirm another process is not consuming the
configured reserve. The automatic retry preserves the numerical trajectory; if
all workload fallbacks are exhausted, increase the reserve or lower the profile
ceilings and resume the last committed checkpoint.

### `Protocol 3 implicit solve failed`

Use the launcher matching the hardware family. The long-horizon runtime now
retries synchronized near-threshold forward and adjoint failures with an
adaptively smaller timestep. If all retries reach `minimum_time_step`, inspect
the recorded residuals and energy-law diagnostics instead of loosening the
acceptance tolerance. Relevant controls are `time_step`, `minimum_time_step`,
`maximum_time_step`, and `solver_retry_limit`.

### NCCL hang

Check that every rank sees the same UID descriptor and configuration, then run:

```bash
NCCL_DEBUG=INFO nvidia-smi topo -m
```

Do not launch two jobs over the same physical device list.

### No `best_apex`

Inspect the newest validation result. `best_apex` requires complete eval-70 and
eval-90 image/camera coverage plus valid extracted assets. Use `latest` or
`best_energy` only for diagnosis; do not silently weaken the apex gate.

### Checkpoint checksum failure

The payload is incomplete or corrupted in storage/transfer. Resume another
committed checkpoint. Do not edit `manifest.json` to bypass a payload mismatch.

## 21. Reproducible release sequence

```bash
cd /mnt/sda/hf/MVG/Base/MeshFleet
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate trellis
export PATH="${CONDA_PREFIX}/bin:${PATH}"
hash -r
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

cd second_jet_contact_measure
MAX_JOBS=8 python setup.py build_ext --inplace
cd ..
CUDA_VISIBLE_DEVICES=0 python -m pytest -q
python -m compileall second_jet_contact_measure

CUDA_VISIBLE_DEVICES=0,1 \
  ./second_jet_contact_measure/scripts/train_long_a6000_2gpu.sh

CUDA_VISIBLE_DEVICES=0 \
  ./second_jet_contact_measure/scripts/evaluate_best.sh \
  second_jet_contact_measure/runs/a6000_2gpu_long best_apex

CUDA_VISIBLE_DEVICES=0 \
  ./second_jet_contact_measure/scripts/extract_best.sh \
  second_jet_contact_measure/runs/a6000_2gpu_long best_apex
```

For a new experiment, always use a new `run_id`, preserve the configuration,
and record the explicit physical GPU list alongside the resulting run directory.
