#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT_DIR/logs/env_setup"
REPORT="$LOG_DIR/build_and_validate_vren_report.json"
mkdir -p "$LOG_DIR"

export PYTHONPATH="$ROOT_DIR/models/csrc:$ROOT_DIR:${PYTHONPATH:-}"

write_report() {
  local status="$1"
  local reason="$2"
  local build_tail="${3:-}"
  python - "$REPORT" "$status" "$reason" "$build_tail" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
report = {
    "status": sys.argv[2],
    "reason": sys.argv[3] or None,
    "build_vren_log_tail": sys.argv[4] or None,
    "logs": {
        "verify_env": "logs/env_setup/verify_rtx5090_env.log",
        "build_vren": "logs/cuda_validation/build_vren.log",
        "cuda_validation": "logs/env_setup/run_cuda_validation.log"
    },
    "outputs": {
        "verify_env_json": "logs/env_setup/verify_rtx5090_env.json",
        "cuda_validation_report": "logs/cuda_validation/cuda_validation_report.json",
        "benchmark_json": "benchmarks/phi_compositor_benchmark.json",
        "benchmark_md": "benchmarks/phi_compositor_benchmark.md"
    }
}
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
PY
}

run_step() {
  local name="$1"
  local logfile="$2"
  shift 2
  echo "== $name =="
  if "$@" >"$logfile" 2>&1; then
    cat "$logfile"
  else
    local rc=$?
    cat "$logfile" >&2
    local reason="$name failed with exit code $rc"
    local tail_text=""
    if [[ -f "$ROOT_DIR/logs/cuda_validation/build_vren.log" ]]; then
      tail_text="$(tail -n 80 "$ROOT_DIR/logs/cuda_validation/build_vren.log")"
    fi
    write_report "failed" "$reason" "$tail_text"
    exit "$rc"
  fi
}

cd "$ROOT_DIR"

run_step "verify_rtx5090_env" "$LOG_DIR/verify_rtx5090_env.log" \
  python "$ROOT_DIR/scripts/verify_rtx5090_env.py"

run_step "build_vren" "$LOG_DIR/build_vren_driver.log" \
  bash "$ROOT_DIR/scripts/build_vren.sh"

run_step "run_cuda_validation" "$LOG_DIR/run_cuda_validation.log" \
  bash "$ROOT_DIR/scripts/run_cuda_validation.sh"

write_report "ok" ""
cat "$REPORT"
