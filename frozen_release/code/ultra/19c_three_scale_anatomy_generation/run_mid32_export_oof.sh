#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

OOF_NAME="${OOF_NAME:-step19c_mid32_crossfit_v1}"
RUN_TEMPLATE="${RUN_TEMPLATE:-step19c_mid32_crossfit_fold{fold}}"
DEVICE="${DEVICE:-cuda}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-1}"

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/19c_three_scale_anatomy_generation/scripts/export_mid32_oof.py \
  --run-template "$RUN_TEMPLATE" \
  --output-dir "code/ultra/19c_three_scale_anatomy_generation/oof/$OOF_NAME" \
  --sample-batch-size "$SAMPLE_BATCH_SIZE" \
  --device "$DEVICE"
