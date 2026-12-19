#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required}"
SPATIAL_DOWNSAMPLE="${SPATIAL_DOWNSAMPLE:-4}"
LATENT_CHANNELS="${LATENT_CHANNELS:-4}"
BASE_CHANNELS="${BASE_CHANNELS:-24}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-20}"
BATCH_SIZE="${BATCH_SIZE:-1}"
SEED="${SEED:-20260721}"
DEVICE="${DEVICE:-cuda}"
SPLIT_MANIFEST="${SPLIT_MANIFEST:-code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv}"
OUTPUT_DIR="${OUTPUT_DIR:-code/ultra/14c_high_resolution_autoencoder/outputs}"

cd "$(dirname "$0")/../../.."
args=(
  code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py
  --run-name "$RUN_NAME" --spatial-downsample "$SPATIAL_DOWNSAMPLE" --latent-channels "$LATENT_CHANNELS"
  --base-channels "$BASE_CHANNELS" --epochs "$EPOCHS" --patience "$PATIENCE" --batch-size "$BATCH_SIZE"
  --seed "$SEED" --device "$DEVICE" --split-manifest "$SPLIT_MANIFEST" --output-dir "$OUTPUT_DIR"
)
if [[ "${NO_AMP:-0}" == "1" ]]; then args+=(--no-amp); fi
if [[ "${NON_DETERMINISTIC:-0}" == "1" ]]; then args+=(--non-deterministic); fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
