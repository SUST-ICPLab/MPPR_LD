#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260726}"
RUN_NAME="${RUN_NAME:-step16c_stage2_qres64_bc40_seed${SEED}}"
SAMPLE_NAME="${SAMPLE_NAME:-${RUN_NAME}_val_ddim100_g1p0}"
DEVICE="${DEVICE:-cuda}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-1}"
ARCHIVED_BASE24="${ARCHIVED_BASE24:-0}"

set --
if [[ "$ARCHIVED_BASE24" == "1" ]]; then
  set -- --allow-archived-base24
fi

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/16c_multiscale_latent_diffusion/scripts/sample_stage2_validation.py \
  --formal \
  --checkpoint "code/ultra/16c_multiscale_latent_diffusion/outputs/$RUN_NAME/checkpoints/best.pt" \
  --output-dir "code/ultra/16c_multiscale_latent_diffusion/samples/$SAMPLE_NAME" \
  --ddim-steps 100 \
  --guidance-scale 1.0 \
  --sample-batch-size "$SAMPLE_BATCH_SIZE" \
  --device "$DEVICE" \
  "$@"
