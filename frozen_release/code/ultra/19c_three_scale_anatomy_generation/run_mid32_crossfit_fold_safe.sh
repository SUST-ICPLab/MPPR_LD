#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
FOLD="${FOLD:?Set FOLD=0..4}"
case "$FOLD" in 0) SEED=20260750;; 1) SEED=20260751;; 2) SEED=20260752;; 3) SEED=20260753;; 4) SEED=20260754;; *) echo "FOLD must be 0..4" >&2; exit 2;; esac
RUN_NAME="step19c_mid32_crossfit_fold${FOLD}"
resume_args=(); if [[ "${RESUME:-0}" == "1" ]]; then resume_args+=(--resume); fi
CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" python code/ultra/19c_three_scale_anatomy_generation/scripts/run_mid32_crossfit_entry.py \
  --fold "$FOLD" --run-name "$RUN_NAME" --seed "$SEED" --target-updates 4620 --device "${DEVICE:-cuda}" \
  --batch-size 1 --gradient-accumulation-steps 4 --base-channels 40 --time-dim 192 --attention-heads 4 --dropout .10 \
  --learning-rate 1e-4 --minimum-learning-rate-fraction .05 --weight-decay 1e-4 --grad-clip 1.0 --ema-decay .999 \
  --timesteps 1000 --cosine-offset .008 --oof-low-probability .5 --condition-dropout .1 --lesion-condition-dropout .1 \
  --left-right-flip-probability .5 --lesion-fraction-loss-weight 2 --lesion-presence-loss-weight 2 --support-loss-weight .5 \
  --support-boundary-loss-weight 1 --checkpoint-every-epochs 10 --log-every-epochs 10 --amp --deterministic "${resume_args[@]}"
