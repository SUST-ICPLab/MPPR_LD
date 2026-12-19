#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

OOF_NAME="${OOF_NAME:-step16c_stage1_crossfit_v1}"
AUDIT_NAME="${AUDIT_NAME:-step16c_stage1_crossfit_oof_gate}"
DEVICE="${DEVICE:-cuda}"

python code/ultra/16c_multiscale_latent_diffusion/scripts/audit_stage1_oof.py \
  --oof-payload "code/ultra/16c_multiscale_latent_diffusion/oof/$OOF_NAME/stage1_train_oof_low.pt" \
  --output-dir "code/ultra/16c_multiscale_latent_diffusion/evaluation/$AUDIT_NAME" \
  --device "$DEVICE"
