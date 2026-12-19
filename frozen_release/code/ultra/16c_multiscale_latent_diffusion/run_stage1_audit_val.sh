#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260724}"
RUN_NAME="${RUN_NAME:-step16c_stage1_low16_seed${SEED}}"
SAMPLE_NAME="${SAMPLE_NAME:-${RUN_NAME}_val_ddim100_g1p5}"
AUDIT_NAME="${AUDIT_NAME:-${RUN_NAME}_val_gate}"
CHECKPOINT="${CHECKPOINT:-code/ultra/16c_multiscale_latent_diffusion/outputs/${RUN_NAME}/checkpoints/best.pt}"
DEVICE="${DEVICE:-cuda}"

python code/ultra/16c_multiscale_latent_diffusion/scripts/audit_stage1_low16.py \
  --checkpoint "$CHECKPOINT" \
  --sample-payload "code/ultra/16c_multiscale_latent_diffusion/samples/$SAMPLE_NAME/stage1_validation_samples.pt" \
  --output-dir "code/ultra/16c_multiscale_latent_diffusion/evaluation/$AUDIT_NAME" \
  --device "$DEVICE"

