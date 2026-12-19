#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260736}"
RUN_NAME="${RUN_NAME:-step19c_high64_q2_bc24_seed${SEED}}"
AUDIT_DIR="${AUDIT_DIR:-code/ultra/19c_three_scale_anatomy_generation/audit/high64_formal_seed${SEED}}"

args=(
  code/ultra/19c_three_scale_anatomy_generation/scripts/audit_high64_formal_training.py
  --run-name "$RUN_NAME"
  --expected-seed "$SEED"
  --audit-dir "$AUDIT_DIR"
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
