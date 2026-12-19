#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260726}"
RUN_NAME="${RUN_NAME:-step16c_stage2_qres64_bc40_seed${SEED}}"
SAMPLE_NAME="${SAMPLE_NAME:-${RUN_NAME}_val_ddim100_g1p0}"
AUDIT_NAME="${AUDIT_NAME:-${RUN_NAME}_val_gate}"
DEVICE="${DEVICE:-cuda}"
ARCHIVED_BASE24="${ARCHIVED_BASE24:-0}"

set --
if [[ "$ARCHIVED_BASE24" == "1" ]]; then
  set -- --allow-archived-base24
fi

python code/ultra/16c_multiscale_latent_diffusion/scripts/audit_stage2_validation.py \
  --checkpoint "code/ultra/16c_multiscale_latent_diffusion/outputs/$RUN_NAME/checkpoints/best.pt" \
  --sample-payload "code/ultra/16c_multiscale_latent_diffusion/samples/$SAMPLE_NAME/stage2_validation_samples.pt" \
  --output-dir "code/ultra/16c_multiscale_latent_diffusion/evaluation/$AUDIT_NAME" \
  --device "$DEVICE" \
  "$@"
