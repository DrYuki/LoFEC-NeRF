#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENES="${SCENES:-Buu Chair Sofa Bike Shrub}"
METHOD="${METHOD:-full_method}"
DATA_ROOT="${DATA_ROOT:-}"
LOG_ROOT="${LOG_ROOT:-logs/lom}"
MAX_EPOCHS="${MAX_EPOCHS:-30}"
BATCH_SIZE="${BATCH_SIZE:-8192}"
SEED="${SEED:-0}"
RUN="${RUN:-0}"

CONFIG="$ROOT_DIR/configs/ablation/${METHOD}.json"
if [[ ! -f "$CONFIG" ]]; then
  echo "Missing config: $CONFIG" >&2
  exit 1
fi
if [[ -z "$DATA_ROOT" ]]; then
  echo "DATA_ROOT is not set. Dry-run command output is still available; set RUN=1 only with real data." >&2
fi

for SCENE in $SCENES; do
  EXP_NAME="${METHOD}_${SCENE}_seed${SEED}"
  CMD=(python "$ROOT_DIR/train.py"
    --config "$CONFIG"
    --root_dir "${DATA_ROOT:-/path/to/LOM_ROOT}"
    --dataset_name lom
    --scene "$SCENE"
    --split train
    --split_seed "$SEED"
    --image_variant low
    --num_epochs "$MAX_EPOCHS"
    --batch_size "$BATCH_SIZE"
    --exp_name "$EXP_NAME")
  echo "${CMD[*]}"
  if [[ "$RUN" == "1" ]]; then
    if [[ -z "$DATA_ROOT" || ! -d "$DATA_ROOT/$SCENE" ]]; then
      echo "Missing dataset scene directory: ${DATA_ROOT:-<unset>}/$SCENE" >&2
      exit 1
    fi
    mkdir -p "$LOG_ROOT"
    "${CMD[@]}"
  fi
done
