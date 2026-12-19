#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260724}"
RUN_NAME="${RUN_NAME:-step16c_stage1_low16_seed${SEED}}"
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

python code/ultra/16c_multiscale_latent_diffusion/scripts/train_stage1_low16.py \
  --run-name "$RUN_NAME" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
  --base-channels "$BASE_CHANNELS" \
  --patience-evaluations "$PATIENCE_EVALUATIONS" \
  --seed "$SEED" \
  --device "$DEVICE" \
  "${extra[@]}"

