#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
exec "$PYTHON_EXE" code/ultra/16c_multiscale_latent_diffusion/scripts/audit_multiscale_dataset.py \
  --dataset "${DATASET:-code/ultra/16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt}" \
  --conditions-only "${CONDITIONS_ONLY:-code/ultra/16c_multiscale_latent_diffusion/dataset/step16c_conditions_only.pt}" \
  --latent-path "${LATENT_PATH:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt}" \
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt}" \
  --autoencoder-implementation "${AUTOENCODER_IMPLEMENTATION:-code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py}" \
  --canonical-split "${CANONICAL_SPLIT:-code/ultra/18_downstream_validation/datasets/step18_split_final/holdout/subject_split.csv}" \
  --data-root "${DATA_ROOT:-data-new}" \
  --output-dir "${OUTPUT_DIR:-code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract}"
