#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

RUN_NAME="${RUN_NAME:-step16c_stage2_qres64_smoke}"
DEVICE="${DEVICE:-cuda}"

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/16c_multiscale_latent_diffusion/scripts/train_stage2_residual.py \
  --run-name "$RUN_NAME" \
  --epochs 1 \
  --batch-size 1 \
  --validation-batch-size 1 \
  --gradient-accumulation-steps 1 \
  --base-channels 8 \
  --time-dim 32 \
  --attention-heads 4 \
  --validation-interval 1 \
  --validation-repeats 1 \
  --patience-evaluations 2 \
  --save-every 1 \
  --limit-train-batches 2 \
  --seed 20260726 \
  --device "$DEVICE" \
  --no-amp

