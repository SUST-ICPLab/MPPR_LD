#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260724}"
RUN_NAME="${RUN_NAME:-step16c_stage1_low16_seed${SEED}}"
SAMPLE_NAME="${SAMPLE_NAME:-${RUN_NAME}_val_ddim100_g1p5}"
CHECKPOINT="${CHECKPOINT:-code/ultra/16c_multiscale_latent_diffusion/outputs/${RUN_NAME}/checkpoints/best.pt}"
DEVICE="${DEVICE:-cuda}"

python code/ultra/16c_multiscale_latent_diffusion/scripts/sample_stage1_low16.py \
  --checkpoint "$CHECKPOINT" \
  --output-dir "code/ultra/16c_multiscale_latent_diffusion/samples/$SAMPLE_NAME" \
  --sample-seeds "20260731,20260732,20260733,20260734" \
  --ddim-steps 100 \
  --guidance-scale 1.5 \
  --device "$DEVICE"

