#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/16b_64_latent_diffusion/scripts/build_conditioned_dataset.py
  --latent-path "${LATENT_PATH:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt}"
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt}"
  --data-root "${DATA_ROOT:-data-new}"
  --output-dir "${OUTPUT_DIR:-code/ultra/16b_64_latent_diffusion/conditioned_dataset}"
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
