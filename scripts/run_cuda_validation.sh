#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_DIR="$ROOT_DIR/logs/cuda_validation"
REPORT="$LOG_DIR/cuda_validation_report.json"
mkdir -p "$LOG_DIR"

export PYTHONPATH="$ROOT_DIR/models/csrc:$ROOT_DIR:${PYTHONPATH:-}"

write_report() {
  local status="$1"
  local reason="$2"
  python - "$REPORT" "$status" "$reason" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
status = sys.argv[2]
reason = sys.argv[3]
report = {
    "status": status,
    "reason": reason or None,
    "logs": {
        "check_cuda_env": "logs/cuda_validation/check_cuda_env.log",
        "build_vren": "logs/cuda_validation/build_vren.log",
        "cuda_sigma_eff_test": "logs/cuda_validation/test_cuda_sigma_eff_route.log",
        "benchmark": "logs/cuda_validation/benchmark_phi_compositor.log"
    },
    "outputs": {
        "check_cuda_env_json": "logs/cuda_validation/check_cuda_env.json",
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
    write_report "environment_blocked" "$name failed with exit code $rc"
    exit "$rc"
  fi
}

run_step "check_cuda_env" "$LOG_DIR/check_cuda_env.log" \
  python "$ROOT_DIR/scripts/check_cuda_env.py" --output "$LOG_DIR/check_cuda_env.json"

run_step "build_vren" "$LOG_DIR/build_vren_driver.log" \
  bash "$ROOT_DIR/scripts/build_vren.sh"

run_step "test_cuda_sigma_eff_route" "$LOG_DIR/test_cuda_sigma_eff_route.log" \
  python "$ROOT_DIR/tests/test_cuda_sigma_eff_route.py"

run_step "benchmark_phi_compositor" "$LOG_DIR/benchmark_phi_compositor.log" \
  python "$ROOT_DIR/scripts/benchmark_phi_compositor.py" --num_rays "${NUM_RAYS:-4096}" --num_samples "${NUM_SAMPLES:-64}" --repeats "${REPEATS:-50}"

write_report "ok" ""
cat "$REPORT"
