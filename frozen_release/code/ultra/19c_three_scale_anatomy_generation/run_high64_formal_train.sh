#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."

: "${RUN_NAME:?Set RUN_NAME for the formal High64 run.}"
: "${SEED:?Set SEED for the formal High64 run.}"

exec "$PYTHON_EXE" code/ultra/19c_three_scale_anatomy_generation/scripts/train_high64_formal_entry.py \
  --run-name "$RUN_NAME" \
  --seed "$SEED" \
  --device "${DEVICE:-cuda}" \
  --epochs "${EPOCHS:-400}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --validation-batch-size "${VALIDATION_BATCH_SIZE:-1}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-4}" \
  --base-channels "${BASE_CHANNELS:-24}" \
  --time-dim "${TIME_DIM:-128}" \
  --dropout "${DROPOUT:-0.10}" \
  --attention-heads "${ATTENTION_HEADS:-4}" \
  --learning-rate "${LEARNING_RATE:-0.0001}" \
  --timesteps "${TIMESTEPS:-1000}" \
  --patience-evaluations "${PATIENCE_EVALUATIONS:-20}" \
  --save-every "${SAVE_EVERY:-10}"
