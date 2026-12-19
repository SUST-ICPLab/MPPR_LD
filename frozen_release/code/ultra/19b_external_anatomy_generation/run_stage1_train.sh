#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260730}"
RUN_NAME="${RUN_NAME:-step19b_stage1_low16_seed${SEED}}"
EPOCHS="${EPOCHS:-1500}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}"
BASE_CHANNELS="${BASE_CHANNELS:-48}"
PATIENCE_EVALUATIONS="${PATIENCE_EVALUATIONS:-30}"
DEVICE="${DEVICE:-cuda}"
RESUME="${RESUME:-0}"

extra=()
if [[ "$RESUME" == "1" ]]; then
  extra+=(--resume)
fi

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/19b_external_anatomy_generation/scripts/train_stage1_low16.py \
  --run-name "$RUN_NAME" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
  --base-channels "$BASE_CHANNELS" \
  --patience-evaluations "$PATIENCE_EVALUATIONS" \
  --seed "$SEED" \
  --device "$DEVICE" \
  "${extra[@]}"
