#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/19b_external_anatomy_generation/scripts/build_multiscale_dataset.py
  --latent-path "${LATENT_PATH:-code/ultra/19b_external_anatomy_generation/integration/reencoded_train_val/reencoded_latents.pt}"
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt}"
  --autoencoder-implementation "${AUTOENCODER_IMPLEMENTATION:-code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py}"
  --canonical-split "${CANONICAL_SPLIT:-code/ultra/18_downstream_validation/datasets/step18_split_final/holdout/subject_split.csv}"
  --data-root "${DATA_ROOT:-data-new}"
  --output-dir "${OUTPUT_DIR:-code/ultra/19b_external_anatomy_generation/dataset}"
  --support-threshold-fraction 0.01
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
