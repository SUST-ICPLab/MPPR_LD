#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
RUN_NAME="${RUN_NAME:-}"
MAX_GENERATED="${MAX_GENERATED:-200}"

cd "$(dirname "$0")/../../.."

args=(
  code/ultra/14a_quality_diagnosis/scripts/compare_real_recon_sample.py
  --max-generated "$MAX_GENERATED"
)

if [[ -n "$RUN_NAME" ]]; then
  args+=(--run-name "$RUN_NAME")
fi

"$PYTHON_EXE" "${args[@]}"
