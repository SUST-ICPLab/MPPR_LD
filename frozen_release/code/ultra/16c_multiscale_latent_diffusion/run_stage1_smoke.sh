#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

RUN_NAME="${RUN_NAME:-step16c_stage1_smoke}"
DEVICE="${DEVICE:-cuda}"

python code/ultra/16c_multiscale_latent_diffusion/scripts/train_stage1_low16.py \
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

