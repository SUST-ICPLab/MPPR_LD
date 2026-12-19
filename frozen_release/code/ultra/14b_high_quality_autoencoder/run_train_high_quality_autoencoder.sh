#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
RUN_NAME="${RUN_NAME:-}"
EPOCHS="${EPOCHS:-300}"
BATCH_SIZE="${BATCH_SIZE:-1}"
DEVICE="${DEVICE:-}"
LIMIT_CASES="${LIMIT_CASES:-0}"
WARM_START_CHECKPOINT="${WARM_START_CHECKPOINT:-code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt}"
RECONSTRUCTION_LATENT_SOURCE="${RECONSTRUCTION_LATENT_SOURCE:-sample}"

cd "$(dirname "$0")/../../.."

args=(
  code/ultra/14b_high_quality_autoencoder/scripts/train_high_quality_autoencoder.py
  --epochs "$EPOCHS"
  --batch-size "$BATCH_SIZE"
  --limit-cases "$LIMIT_CASES"
  --reconstruction-latent-source "$RECONSTRUCTION_LATENT_SOURCE"
)

if [[ -n "$RUN_NAME" ]]; then
  args+=(--run-name "$RUN_NAME")
fi

if [[ -n "$DEVICE" ]]; then
  args+=(--device "$DEVICE")
fi

if [[ -n "$WARM_START_CHECKPOINT" ]]; then
  args+=(--warm-start-checkpoint "$WARM_START_CHECKPOINT")
fi

"$PYTHON_EXE" "${args[@]}"
