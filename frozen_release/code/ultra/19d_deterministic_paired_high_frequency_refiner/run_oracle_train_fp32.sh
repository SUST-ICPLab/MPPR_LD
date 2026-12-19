#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19d_deterministic_paired_high_frequency_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${RUN_NAME:?Set RUN_NAME}"
: "${SEED:?Set SEED to an authorized formal seed}"

"$PYTHON_BIN" "$STEP_DIR/scripts/train_oracle_refiner.py" \
  --formal \
  --run-name "$RUN_NAME" \
  --epochs "${EPOCHS:-300}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --validation-batch-size "${VAL_BATCH_SIZE:-1}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-4}" \
  --base-channels "${BASE_CHANNELS:-24}" \
  --dropout "${DROPOUT:-0.05}" \
  --learning-rate "${LEARNING_RATE:-0.0001}" \
  --patience-evaluations "${PATIENCE_EVALUATIONS:-30}" \
  --ema-decay "${EMA_DECAY:-0.999}" \
  --seed "$SEED" \
  --device "${DEVICE:-cuda}" \
  --no-amp
