#!/usr/bin/env bash
set -euo pipefail

STEP10_DIR="${STEP10_DIR:-code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/lesion_cond_idx0_repeat8_20260623_174922}"
STEP11_DIR="${STEP11_DIR:-code/step_11_anatomy_conditioned_latent_diffusion/samples/step11_idx0_repeat8_full_20260623_185057}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_11_anatomy_conditioned_latent_diffusion/outputs/evaluation/step10_vs_step11}"

python code/step_11_anatomy_conditioned_latent_diffusion/compare_step10_step11_samples.py \
  --step10-dir "${STEP10_DIR}" \
  --step11-dir "${STEP11_DIR}" \
  --output-dir "${OUTPUT_DIR}"
