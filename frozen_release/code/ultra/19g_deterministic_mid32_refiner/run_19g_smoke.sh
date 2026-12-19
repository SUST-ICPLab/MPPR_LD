#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19g_deterministic_mid32_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${RUN_NAME:?Set RUN_NAME}"

"$PYTHON_BIN" "$STEP_DIR/scripts/train_mid32_refiner.py" \
  --run-name "$RUN_NAME" \
  --smoke \
  --fold 0 \
  --epochs 2 \
  --batch-size 1 \
  --validation-batch-size 1 \
  --gradient-accumulation-steps 1 \
  --base-channels 24 \
  --max-fit-cases "${MAX_FIT_CASES:-4}" \
  --max-heldout-cases "${MAX_HELDOUT_CASES:-2}" \
  --seed 20260760 \
  --device "${DEVICE:-cuda}" \
  --no-amp
