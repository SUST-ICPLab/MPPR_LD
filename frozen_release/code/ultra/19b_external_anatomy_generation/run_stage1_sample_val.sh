#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260730}"
RUN_NAME="${RUN_NAME:-step19b_stage1_low16_seed${SEED}}"
SAMPLE_NAME="${SAMPLE_NAME:-${RUN_NAME}_val_ddim100_g1p5}"
CHECKPOINT="${CHECKPOINT:-code/ultra/19b_external_anatomy_generation/outputs/${RUN_NAME}/checkpoints/best.pt}"
DEVICE="${DEVICE:-cuda}"

python code/ultra/19b_external_anatomy_generation/scripts/sample_stage1_low16.py \
  --checkpoint "$CHECKPOINT" \
  --output-dir "code/ultra/19b_external_anatomy_generation/samples/$SAMPLE_NAME" \
  --sample-seeds "20260801,20260802,20260803,20260804" \
  --ddim-steps 100 \
  --guidance-scale 1.5 \
  --device "$DEVICE"
