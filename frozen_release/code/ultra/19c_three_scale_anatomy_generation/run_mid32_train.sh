#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
SEED="${SEED:-20260734}"
if [[ "$SEED" != "20260734" && "$SEED" != "20260735" ]]; then
  echo "Formal Mid32 seed must be 20260734 or 20260735" >&2
  exit 2
fi
RUN_NAME="${RUN_NAME:-step19c_mid32_q2_bc40_seed${SEED}}"
RESUME="${RESUME:-0}"
resume_args=()
if [[ "$RESUME" == "1" ]]; then resume_args+=(--resume); fi

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/19c_three_scale_anatomy_generation/scripts/train_mid32_formal.py \
  --formal --run-name "$RUN_NAME" --seed "$SEED" --device "${DEVICE:-cuda}" \
  --epochs 400 --batch-size 1 --validation-batch-size 1 --gradient-accumulation-steps 4 \
  --base-channels 40 --time-dim 192 --attention-heads 4 --dropout 0.10 \
  --learning-rate 1e-4 --minimum-learning-rate-fraction 0.05 --weight-decay 1e-4 \
  --grad-clip 1.0 --ema-decay 0.999 --timesteps 1000 --cosine-offset 0.008 \
  --oof-low-probability 0.50 --condition-dropout 0.10 --lesion-condition-dropout 0.10 \
  --left-right-flip-probability 0.50 --lesion-fraction-loss-weight 2.0 \
  --lesion-presence-loss-weight 2.0 --support-loss-weight 0.50 --support-boundary-loss-weight 1.0 \
  --validation-interval 10 --validation-repeats 2 --validation-noise-seed 20260910 \
  --patience-evaluations 20 --min-delta 1e-5 --save-every 100 --amp --deterministic \
  "${resume_args[@]}"
