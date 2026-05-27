#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CSRC_DIR="$ROOT_DIR/models/csrc"
VALIDATION_LOG_DIR="$ROOT_DIR/logs/cuda_validation"
LEGACY_LOG_DIR="$ROOT_DIR/logs"
VALIDATION_LOG="$VALIDATION_LOG_DIR/build_vren.log"
LEGACY_LOG="$LEGACY_LOG_DIR/build_vren.log"

mkdir -p "$VALIDATION_LOG_DIR" "$LEGACY_LOG_DIR"

{
  echo "== build_vren.sh =="
  echo "ROOT_DIR=$ROOT_DIR"
  echo "CSRC_DIR=$CSRC_DIR"
  echo "python=$(command -v python)"
  cd "$CSRC_DIR"
  python setup.py build_ext --inplace
} 2>&1 | tee "$VALIDATION_LOG"

cp "$VALIDATION_LOG" "$LEGACY_LOG"
