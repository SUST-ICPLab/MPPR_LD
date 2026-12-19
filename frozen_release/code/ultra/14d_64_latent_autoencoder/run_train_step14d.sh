#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
ARM="${ARM:-highres_c1_s64}"
case "$ARM" in
  highres_c1_s64) RUN_NAME="${RUN_NAME:-step14d_highres_c1_s64}"; LATENT_CHANNELS=1 ;;
  highres_c2_s64) RUN_NAME="${RUN_NAME:-step14d_highres_c2_s64}"; LATENT_CHANNELS=2 ;;
  *) echo "Unknown ARM=$ARM" >&2; exit 1 ;;
esac

cd "$(dirname "$0")/../../.."
args=(
  code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py
  --run-name "$RUN_NAME"
  --spatial-downsample 2
  --latent-channels "$LATENT_CHANNELS"
  --base-channels "${BASE_CHANNELS:-24}"
  --epochs "${EPOCHS:-100}"
  --patience "${PATIENCE:-20}"
  --batch-size "${BATCH_SIZE:-4}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-1}"
  --seed "${SEED:-20260722}"
  --device "${DEVICE:-cuda}"
  --num-workers "${NUM_WORKERS:-0}"
  --split-manifest "${SPLIT_MANIFEST:-code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv}"
  --output-dir "${OUTPUT_DIR:-code/ultra/14d_64_latent_autoencoder/outputs}"
)
if [[ "${NO_AMP:-0}" == "1" ]]; then args+=(--no-amp); fi
if [[ "${NON_DETERMINISTIC:-0}" == "1" ]]; then args+=(--non-deterministic); fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
