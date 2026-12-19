#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
STEP_ROOT="code/ultra/19c_three_scale_anatomy_generation"
SEED1="20260736"
SEED2="20260737"
SEED1_RUN="step19c_high64_q2_bc24_seed${SEED1}"
SEED2_RUN="step19c_high64_q2_bc24_seed${SEED2}"
SERVER_AUDIT_DIR="${STEP_ROOT}/audit/high64_formal_seed${SEED1}_server"

cd "$(dirname "$0")/../../.."

"$PYTHON_EXE" "${STEP_ROOT}/scripts/audit_high64_formal_training.py" \
  --run-name "$SEED1_RUN" \
  --expected-seed "$SEED1" \
  --audit-dir "$SERVER_AUDIT_DIR" \
  --overwrite

EXPECTED_STATUS="HIGH64_FORMAL_TRAINING_AUDIT_PASS_READY_FOR_SECOND_SEED"
OBSERVED_STATUS="$(tr -d '\r\n' < "${SERVER_AUDIT_DIR}/AUDIT_STATUS.txt")"
if [[ "$OBSERVED_STATUS" != "$EXPECTED_STATUS" ]]; then
  echo "Seed1 audit did not authorize seed2: ${OBSERVED_STATUS}" >&2
  exit 2
fi

SEED2_OUTPUT="${STEP_ROOT}/outputs/${SEED2_RUN}"
if [[ -e "$SEED2_OUTPUT" ]]; then
  echo "Refusing to overwrite existing seed2 output: ${SEED2_OUTPUT}" >&2
  exit 2
fi

export PYTHON_EXE
export RUN_NAME="$SEED2_RUN"
export SEED="$SEED2"
export DEVICE="${DEVICE:-cuda}"
exec bash "${STEP_ROOT}/run_high64_formal_train.sh"
