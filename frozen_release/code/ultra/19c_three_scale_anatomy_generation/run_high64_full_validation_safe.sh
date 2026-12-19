#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
DEVICE="${DEVICE:-cuda}"
STEP_ROOT="code/ultra/19c_three_scale_anatomy_generation"
cd "$(dirname "$0")/../../.."

"$PYTHON_EXE" "${STEP_ROOT}/scripts/audit_high64_formal_training.py" \
  --run-name step19c_high64_q2_bc24_seed20260736 \
  --expected-seed 20260736 \
  --audit-dir "${STEP_ROOT}/audit/high64_formal_seed20260736" \
  --overwrite

"$PYTHON_EXE" "${STEP_ROOT}/scripts/audit_high64_formal_training.py" \
  --run-name step19c_high64_q2_bc24_seed20260737 \
  --expected-seed 20260737 \
  --audit-dir "${STEP_ROOT}/audit/high64_formal_seed20260737" \
  --overwrite

"$PYTHON_EXE" "${STEP_ROOT}/scripts/audit_high64_two_seed_stability.py" --overwrite

"$PYTHON_EXE" "${STEP_ROOT}/scripts/sample_high64_full_validation.py" --device "$DEVICE"
exec "$PYTHON_EXE" "${STEP_ROOT}/scripts/audit_high64_full_validation.py" --device "$DEVICE"
