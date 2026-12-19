#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/19b_external_anatomy_generation/scripts/audit_decomposition_scale.py
  --dataset "${DATASET:-code/ultra/19b_external_anatomy_generation/dataset/step19b_multiscale_latents.pt}"
  --latent-path "${LATENT_PATH:-code/ultra/19b_external_anatomy_generation/integration/reencoded_train_val/reencoded_latents.pt}"
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt}"
  --autoencoder-implementation "${AUTOENCODER_IMPLEMENTATION:-code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py}"
  --support-visual-gate "${SUPPORT_VISUAL_GATE:-code/ultra/19b_external_anatomy_generation/audit/dataset_contract/SUPPORT_VISUAL_GATE.json}"
  --numeric-audit "${NUMERIC_AUDIT:-code/ultra/19b_external_anatomy_generation/audit/dataset_contract/audit_summary.json}"
  --data-root "${DATA_ROOT:-data-new}"
  --output-dir "${OUTPUT_DIR:-code/ultra/19b_external_anatomy_generation/audit/decomposition_scale}"
  --num-cases "${NUM_CASES:-6}"
  --device "${DEVICE:-cuda}"
)
exec "$PYTHON_EXE" "${args[@]}"
