#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCENES="${SCENES:-Buu Chair Sofa Bike Shrub}"
METHODS="${METHODS:-baseline_ngp phi_ngp sampling_ngp full_method}"
TASK="${TASK:-train}"
RUN="${RUN:-0}"

for METHOD in $METHODS; do
  for SCENE in $SCENES; do
    if [[ "$TASK" == "eval" ]]; then
      METHOD="$METHOD" SCENES="$SCENE" RUN="$RUN" "$ROOT_DIR/scripts/eval_lom_all.sh"
    elif [[ "$TASK" == "train" ]]; then
      METHOD="$METHOD" SCENES="$SCENE" RUN="$RUN" "$ROOT_DIR/scripts/train_lom_all.sh"
    else
      echo "Unknown TASK=$TASK; expected train or eval" >&2
      exit 1
    fi
  done
done
