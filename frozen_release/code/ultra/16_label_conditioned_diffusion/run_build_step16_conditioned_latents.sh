#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
STEP14B_LATENTS="${STEP14B_LATENTS:-code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24_reencoded_latents/reencoded_latents.pt}"
CONDITION_PAYLOAD="${CONDITION_PAYLOAD:-code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-code/ultra/16_label_conditioned_diffusion/conditioned_dataset}"

cd "$(dirname "$0")/../../.."

"$PYTHON_EXE" code/ultra/16_label_conditioned_diffusion/scripts/build_step16_conditioned_latents.py \
  --step14b-latents "$STEP14B_LATENTS" \
  --condition-payload "$CONDITION_PAYLOAD" \
  --output-dir "$OUTPUT_DIR"
