#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

OOF_NAME="${OOF_NAME:-step16c_stage1_crossfit_v1}"
RUN_TEMPLATE="${RUN_TEMPLATE:-step16c_stage1_crossfit_fold{fold}}"
DEVICE="${DEVICE:-cuda}"

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/16c_multiscale_latent_diffusion/scripts/export_stage1_oof.py \
  --run-template "$RUN_TEMPLATE" \
  --output-dir "code/ultra/16c_multiscale_latent_diffusion/oof/$OOF_NAME" \
  --device "$DEVICE"
