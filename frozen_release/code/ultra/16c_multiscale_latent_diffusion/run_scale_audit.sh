#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/16c_multiscale_latent_diffusion/scripts/audit_decomposition_scale.py
  --dataset "${DATASET:-code/ultra/16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt}"
  --latent-path "${LATENT_PATH:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt}"
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt}"
  --autoencoder-implementation "${AUTOENCODER_IMPLEMENTATION:-code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py}"
  --support-visual-gate "${SUPPORT_VISUAL_GATE:-code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/SUPPORT_VISUAL_GATE.json}"
  --numeric-audit "${NUMERIC_AUDIT:-code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/audit_summary.json}"
  --data-root "${DATA_ROOT:-data-new}"
  --output-dir "${OUTPUT_DIR:-code/ultra/16c_multiscale_latent_diffusion/audit/decomposition_scale}"
  --num-cases "${NUM_CASES:-6}"
  --device "${DEVICE:-cuda}"
)
exec "$PYTHON_EXE" "${args[@]}"
