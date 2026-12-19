#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19d_deterministic_paired_high_frequency_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"

"$PYTHON_BIN" "$STEP_DIR/scripts/train_oracle_refiner.py" \
  --run-name "${RUN_NAME:-step19d_oracle_smoke_fp32_seed20260738}" \
  --epochs "${EPOCHS:-2}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --validation-batch-size "${VAL_BATCH_SIZE:-1}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-1}" \
  --base-channels "${BASE_CHANNELS:-8}" \
  --dropout "${DROPOUT:-0.0}" \
  --max-train-cases "${MAX_TRAIN_CASES:-4}" \
  --max-val-cases "${MAX_VAL_CASES:-2}" \
  --limit-train-batches "${LIMIT_TRAIN_BATCHES:-2}" \
  --limit-val-batches "${LIMIT_VAL_BATCHES:-1}" \
  --patience-evaluations "${PATIENCE_EVALUATIONS:-2}" \
  --ema-decay "${EMA_DECAY:-0.0}" \
  --seed "${SEED:-20260738}" \
  --device "${DEVICE:-cuda}" \
  --no-amp
