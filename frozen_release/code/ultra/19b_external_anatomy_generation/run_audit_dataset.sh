#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
exec "$PYTHON_EXE" code/ultra/19b_external_anatomy_generation/scripts/audit_multiscale_dataset.py \
  --dataset "${DATASET:-code/ultra/19b_external_anatomy_generation/dataset/step19b_multiscale_latents.pt}" \
  --conditions-only "${CONDITIONS_ONLY:-code/ultra/19b_external_anatomy_generation/dataset/step19b_conditions_only.pt}" \
  --latent-path "${LATENT_PATH:-code/ultra/19b_external_anatomy_generation/integration/reencoded_train_val/reencoded_latents.pt}" \
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt}" \
  --autoencoder-implementation "${AUTOENCODER_IMPLEMENTATION:-code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py}" \
  --canonical-split "${CANONICAL_SPLIT:-code/ultra/18_downstream_validation/datasets/step18_split_final/holdout/subject_split.csv}" \
  --data-root "${DATA_ROOT:-data-new}" \
  --output-dir "${OUTPUT_DIR:-code/ultra/19b_external_anatomy_generation/audit/dataset_contract}"
