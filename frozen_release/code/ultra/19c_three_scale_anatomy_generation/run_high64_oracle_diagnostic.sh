#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
DEVICE="${DEVICE:-cuda}"
STEP_ROOT="code/ultra/19c_three_scale_anatomy_generation"
cd "$(dirname "$0")/../../.."

"$PYTHON_EXE" "${STEP_ROOT}/scripts/sample_high64_oracle_validation.py" --device "$DEVICE"
exec "$PYTHON_EXE" "${STEP_ROOT}/scripts/audit_high64_oracle_comparison.py" --device "$DEVICE"
