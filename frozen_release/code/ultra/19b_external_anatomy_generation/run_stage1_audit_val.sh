#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260730}"
RUN_NAME="${RUN_NAME:-step19b_stage1_low16_seed${SEED}}"
SAMPLE_NAME="${SAMPLE_NAME:-${RUN_NAME}_val_ddim100_g1p5}"
AUDIT_NAME="${AUDIT_NAME:-${RUN_NAME}_val_gate}"
CHECKPOINT="${CHECKPOINT:-code/ultra/19b_external_anatomy_generation/outputs/${RUN_NAME}/checkpoints/best.pt}"
DEVICE="${DEVICE:-cuda}"

python code/ultra/19b_external_anatomy_generation/scripts/audit_stage1_low16.py \
  --checkpoint "$CHECKPOINT" \
  --sample-payload "code/ultra/19b_external_anatomy_generation/samples/$SAMPLE_NAME/stage1_validation_samples.pt" \
  --output-dir "code/ultra/19b_external_anatomy_generation/evaluation/$AUDIT_NAME" \
  --device "$DEVICE"

