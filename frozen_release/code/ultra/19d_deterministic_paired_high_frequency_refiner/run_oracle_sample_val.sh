#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19d_deterministic_paired_high_frequency_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${TRAIN_RUN:?Set TRAIN_RUN}"
: "${RUN_NAME:?Set RUN_NAME}"

"$PYTHON_BIN" "$STEP_DIR/scripts/sample_oracle_validation.py" \
  --checkpoint "$STEP_DIR/outputs/$TRAIN_RUN/checkpoints/best.pt" \
  --run-contract "$STEP_DIR/outputs/$TRAIN_RUN/run_contract.json" \
  --training-summary "$STEP_DIR/outputs/$TRAIN_RUN/training_summary.json" \
  --output-dir "$STEP_DIR/samples/$RUN_NAME" \
  --batch-size "${BATCH_SIZE:-1}" \
  --device "${DEVICE:-cuda}"
