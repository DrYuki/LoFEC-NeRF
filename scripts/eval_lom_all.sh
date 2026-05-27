#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENES="${SCENES:-Buu Chair Sofa Bike Shrub}"
METHOD="${METHOD:-full_method}"
RENDER_MODE="${RENDER_MODE:-low_light}"
DATA_ROOT="${DATA_ROOT:-}"
CKPT_ROOT="${CKPT_ROOT:-ckpts/lom}"
CKPT_PATH="${CKPT_PATH:-}"
MAX_EPOCHS="${MAX_EPOCHS:-30}"
SEED="${SEED:-0}"
RUN="${RUN:-0}"

CONFIG="$ROOT_DIR/configs/ablation/${METHOD}.json"
if [[ "$RENDER_MODE" == "normal_light" ]]; then
  CONFIG="$ROOT_DIR/configs/ablation/normal_light_eval.json"
fi
if [[ ! -f "$CONFIG" ]]; then
  echo "Missing config: $CONFIG" >&2
  exit 1
fi

for SCENE in $SCENES; do
  EXP_NAME="${METHOD}_${SCENE}_seed${SEED}_${RENDER_MODE}_eval"
  DEFAULT_CKPT="$CKPT_ROOT/${METHOD}_${SCENE}_seed${SEED}/epoch=$((MAX_EPOCHS - 1))_slim.ckpt"
  SCENE_CKPT="${CKPT_PATH:-$DEFAULT_CKPT}"
  CMD=(python "$ROOT_DIR/train.py"
    --config "$CONFIG"
    --root_dir "${DATA_ROOT:-/path/to/LOM_ROOT}"
    --dataset_name lom
    --scene "$SCENE"
    --split test
    --split_seed "$SEED"
    --image_variant low
    --render_mode "$RENDER_MODE"
    --val_only
    --ckpt_path "$SCENE_CKPT"
    --exp_name "$EXP_NAME")
  echo "${CMD[*]}"
  if [[ "$RUN" == "1" ]]; then
    if [[ -z "$DATA_ROOT" || ! -d "$DATA_ROOT/$SCENE" ]]; then
      echo "Missing dataset scene directory: ${DATA_ROOT:-<unset>}/$SCENE" >&2
      exit 1
    fi
    if [[ ! -f "$SCENE_CKPT" ]]; then
      echo "Missing checkpoint: $SCENE_CKPT" >&2
      exit 1
    fi
    "${CMD[@]}"
  fi
done
