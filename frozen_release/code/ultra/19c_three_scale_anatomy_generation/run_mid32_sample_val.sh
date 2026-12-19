#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
SEED="${SEED:-20260734}"
if [[ "$SEED" != "20260734" && "$SEED" != "20260735" ]]; then
  echo "Mid32 validation seed must be 20260734 or 20260735" >&2
  exit 2
fi
RUN_NAME="step19c_mid32_q2_bc40_seed${SEED}"
SAMPLE_NAME="${SAMPLE_NAME:-step19c_mid32_q2_seed${SEED}_val_ddim100_g1p0}"

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/19c_three_scale_anatomy_generation/scripts/sample_mid32_validation.py \
  --training-seed "$SEED" \
  --checkpoint "code/ultra/19c_three_scale_anatomy_generation/outputs/${RUN_NAME}/checkpoints/best.pt" \
  --training-summary "code/ultra/19c_three_scale_anatomy_generation/outputs/${RUN_NAME}/training_summary.json" \
  --output-dir "code/ultra/19c_three_scale_anatomy_generation/samples/${SAMPLE_NAME}" \
  --sample-batch-size "${SAMPLE_BATCH_SIZE:-1}" \
  --device "${DEVICE:-cuda}"
