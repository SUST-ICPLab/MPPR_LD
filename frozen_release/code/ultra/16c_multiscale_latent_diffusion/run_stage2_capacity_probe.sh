#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

BASE_CHANNELS="${BASE_CHANNELS:-40}"
BATCH_SIZE="${BATCH_SIZE:-1}"
DEVICE="${DEVICE:-cuda}"
OUTPUT_NAME="${OUTPUT_NAME:-base${BASE_CHANNELS}_bs${BATCH_SIZE}}"
ROOT="code/ultra/16c_multiscale_latent_diffusion"

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python "$ROOT/scripts/probe_stage2_capacity.py" \
  --output "$ROOT/audit/stage2_capacity/${OUTPUT_NAME}.json" \
  --base-channels "$BASE_CHANNELS" \
  --time-dim 192 \
  --attention-heads 4 \
  --dropout 0.10 \
  --batch-size "$BATCH_SIZE" \
  --learning-rate 1e-4 \
  --weight-decay 1e-4 \
  --grad-clip 1.0 \
  --timesteps 1000 \
  --cosine-offset 0.008 \
  --lesion-fraction-loss-weight 2.0 \
  --lesion-presence-loss-weight 2.0 \
  --support-loss-weight 0.50 \
  --support-boundary-loss-weight 1.0 \
  --seed 20260728 \
  --device "$DEVICE" \
  --amp
