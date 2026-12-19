#!/usr/bin/env bash
set -euo pipefail
PYTHON_EXE="${PYTHON_EXE:-python3}"
CHECKPOINT="${CHECKPOINT:?CHECKPOINT is required}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/14c_high_resolution_autoencoder/scripts/evaluate_highres_autoencoder.py
  --checkpoint "$CHECKPOINT" --run-name "$RUN_NAME"
  --split-manifest "${SPLIT_MANIFEST:-code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv}"
  --split "${SPLIT:-val}" --device "${DEVICE:-cuda}"
  --output-root "${OUTPUT_ROOT:-code/ultra/14d_64_latent_autoencoder/evaluation}"
  --batch-size "${BATCH_SIZE:-1}" --num-workers "${NUM_WORKERS:-0}"
  --save-reconstructions
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
