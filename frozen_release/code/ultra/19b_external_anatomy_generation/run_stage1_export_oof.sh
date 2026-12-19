#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

OOF_NAME="${OOF_NAME:-step19b_stage1_crossfit_v1}"
RUN_TEMPLATE="${RUN_TEMPLATE:-step19b_stage1_crossfit_fold{fold}}"
DEVICE="${DEVICE:-cuda}"

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/19b_external_anatomy_generation/scripts/export_stage1_oof.py \
  --run-template "$RUN_TEMPLATE" \
  --output-dir "code/ultra/19b_external_anatomy_generation/oof/$OOF_NAME" \
  --device "$DEVICE"
