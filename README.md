# LoFEC-NeRF

This repository contains the main source code for LoFEC-NeRF low-light neural
rendering experiments. It is intentionally a code-only GitHub release: datasets,
checkpoints, rendered outputs, logs, paper build products, and full experiment
artifacts are not committed.

## Contents

- `train.py`, `models/`, `datasets/`, `losses.py`, and `training_utils.py`:
  the PyTorch/Instant-NGP style LoFEC implementation.
- `models/csrc/`: CUDA extension source for ray marching and volume rendering.
  Build outputs are excluded.
- `external_baselines/camp_zipnerf/`: the Camp-ZipNeRF/Zip-NeRF code path used
  for LoFEC-style concealment and exposure-anchor experiments.
- `configs/ablation/`: small JSON configs for the PyTorch ablation routes.
- `configs/expanded_d3/`: text-only example Gin configs for LoFEC/D3 runs.
- `scripts/`: lightweight launch, validation, rendering, and metric helpers.
- `tests/`: focused regression tests for routing, configs, losses, and dataset
  behavior.

## Not Included

The following are deliberately excluded from git:

- `data/`, `ckpts/`, `external_ckpts/`, `results/`, `logs/`, `wandb/`;
- trained weights and checkpoint arrays;
- rendered frames, videos, contact sheets, and paper figures;
- full artifact archives, runner logs, and local environment directories.

Put large artifacts in GitHub Releases, Zenodo, OSF, or another archive rather
than committing them to the repository history.

## Low-Only Protocol

LoFEC-NeRF training uses low-light observations only. High-light or
well-exposed references are evaluation-only and must not be used for loss
construction, exposure-target selection, checkpoint selection, masking, color
statistics, or qualitative example selection.

## Environment Sketch

Install Python dependencies first:

```bash
python -m pip install -r requirements.txt
```

For the PyTorch/NGP route, build the CUDA extension:

```bash
bash scripts/build_vren.sh
```

For the Camp-ZipNeRF route, install the local package in editable mode:

```bash
python -m pip install -e external_baselines/camp_zipnerf
export PYTHONPATH="$PWD/external_baselines/camp_zipnerf:$PYTHONPATH"
```

CUDA, PyTorch, JAX, and tiny-cuda-nn versions should be matched to the target
machine. The repository excludes compiled binaries, so each machine should
build its own CUDA extension.

## Example Commands

PyTorch/NGP smoke-style training command:

```bash
python train.py \
  --dataset_name lom \
  --root_dir /path/to/LOM \
  --scene buu \
  --image_variant low \
  --config configs/ablation/full_method.json \
  --num_epochs 1
```

Camp-ZipNeRF LoFEC/D3 example:

```bash
python -m camp_zipnerf.train \
  --gin_configs=configs/expanded_d3/lom_buu_d3_10k_expanded.gin \
  --gin_bindings="Config.data_dir = '/path/to/LOM/buu/low'" \
  --gin_bindings="Config.checkpoint_dir = '/path/to/output/lofec_buu'" \
  --gin_bindings="Config.max_steps = 10000"
```

The expanded Gin files are text snapshots. Override local paths with
`--gin_bindings` before running on another machine.

## Validation

Useful checks before committing:

```bash
find . -type f -size +5M -print
find . -type f \( -name '*.pth' -o -name '*.pt' -o -name '*.ckpt' -o -name '*.npy' -o -name '*.npz' -o -name '*.mp4' -o -name '*.png' \) -print
PYTHONPYCACHEPREFIX=/tmp/lofec_pycache python -m compileall -q .
bash -n scripts/*.sh
```
