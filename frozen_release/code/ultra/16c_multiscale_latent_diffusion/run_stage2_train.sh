#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED="${SEED:-20260726}"
if [[ "$SEED" != "20260726" && "$SEED" != "20260727" ]]; then
  echo "Formal Stage 2 seed must be 20260726 or 20260727" >&2
  exit 2
fi
RUN_NAME="${RUN_NAME:-step16c_stage2_qres64_bc40_seed${SEED}}"
EPOCHS="${EPOCHS:-400}"
BATCH_SIZE="${BATCH_SIZE:-1}"
VALIDATION_BATCH_SIZE="${VALIDATION_BATCH_SIZE:-1}"
GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-4}"
BASE_CHANNELS="${BASE_CHANNELS:-40}"
PATIENCE="${PATIENCE:-20}"
DEVICE="${DEVICE:-cuda}"
RESUME="${RESUME:-0}"

resume_args=()
if [[ "$RESUME" == "1" ]]; then
  resume_args+=(--resume)
fi

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/16c_multiscale_latent_diffusion/scripts/train_stage2_residual.py \
  --formal \
  --run-name "$RUN_NAME" \
  --epochs "$EPOCHS" \
  --batch-size "$BATCH_SIZE" \
  --validation-batch-size "$VALIDATION_BATCH_SIZE" \
  --gradient-accumulation-steps "$GRADIENT_ACCUMULATION_STEPS" \
  --base-channels "$BASE_CHANNELS" \
  --time-dim 192 \
  --attention-heads 4 \
  --dropout 0.10 \
  --learning-rate 1e-4 \
  --minimum-learning-rate-fraction 0.05 \
  --weight-decay 1e-4 \
  --grad-clip 1.0 \
  --ema-decay 0.999 \
  --timesteps 1000 \
  --cosine-offset 0.008 \
  --oof-low-probability 0.50 \
  --condition-dropout 0.10 \
  --lesion-condition-dropout 0.10 \
  --left-right-flip-probability 0.50 \
  --lesion-fraction-loss-weight 2.0 \
  --lesion-presence-loss-weight 2.0 \
  --support-loss-weight 0.50 \
  --support-boundary-loss-weight 1.0 \
  --validation-interval 10 \
  --validation-repeats 2 \
  --validation-noise-seed 20260900 \
  --patience-evaluations "$PATIENCE" \
  --min-delta 1e-5 \
  --save-every 100 \
  --seed "$SEED" \
  --device "$DEVICE" \
  --amp \
  --activation-checkpointing \
  --deterministic \
  "${resume_args[@]}"
