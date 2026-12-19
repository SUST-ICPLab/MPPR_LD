#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

RUN_NAME="${RUN_NAME:-step19b_stage1_smoke}"
DEVICE="${DEVICE:-cuda}"

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/19b_external_anatomy_generation/scripts/train_stage1_low16.py \
  --run-name "$RUN_NAME" \
  --epochs 2 \
  --batch-size 2 \
  --base-channels 8 \
  --time-dim 64 \
  --attention-heads 4 \
  --validation-interval 1 \
  --validation-repeats 1 \
  --patience-evaluations 2 \
  --save-every 1 \
  --limit-train-batches 2 \
  --device "$DEVICE" \
  --no-activation-checkpointing
