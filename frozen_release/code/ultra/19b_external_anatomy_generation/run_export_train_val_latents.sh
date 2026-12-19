#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/19b_external_anatomy_generation/scripts/export_train_val_latents.py
  --checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt}"
  --integration-contract "${INTEGRATION_CONTRACT:-code/ultra/19b_external_anatomy_generation/integration/STEP19B_INTEGRATION_CONTRACT.json}"
  --split-manifest "${SPLIT_MANIFEST:-code/ultra/18_downstream_validation/datasets/step18_split_final/holdout/subject_split.csv}"
  --data-root "${DATA_ROOT:-data-new}"
  --metadata "${METADATA:-data-new/BONBID_HIE/metadata.csv}"
  --splits train,val
  --output-dir "${OUTPUT_DIR:-code/ultra/19b_external_anatomy_generation/integration/reencoded_train_val}"
  --batch-size "${BATCH_SIZE:-1}"
  --num-workers "${NUM_WORKERS:-0}"
  --device "${DEVICE:-cuda}"
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
