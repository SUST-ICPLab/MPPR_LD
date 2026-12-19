#!/usr/bin/env bash
set -euo pipefail
PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
exec "$PYTHON_EXE" code/ultra/19c_three_scale_anatomy_generation/scripts/train_high64_residual.py \
  --run-name "${RUN_NAME:-step19c_high64_q2_smoke}" --device "${DEVICE:-cuda}" \
  --epochs 1 --batch-size 1 --base-channels 8 --time-dim 32 --attention-heads 4 --timesteps 100 \
  --limit-train-batches 1 --limit-val-batches 1
