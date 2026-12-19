#!/usr/bin/env bash
set -euo pipefail

STEP10_DIR="${STEP10_DIR:-code/step_10_lesion_conditioned_latent_diffusion/samples/lesion_cond_idx0_repeat8_20260623_174922}"
STEP11_DIR="${STEP11_DIR:-code/step_11_anatomy_conditioned_latent_diffusion/samples/step11_idx0_repeat8_full_20260623_185057}"
STEP12_DIR="${STEP12_DIR:-code/step_12_lesion_aware_latent_diffusion/samples/step12_idx0_repeat8_full}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_12_lesion_aware_latent_diffusion/evaluation/step10_step11_step12_idx0}"

python code/step_12_lesion_aware_latent_diffusion/compare_step10_step11_step12_samples.py \
  --sample "step10=${STEP10_DIR}" \
  --sample "step11=${STEP11_DIR}" \
  --sample "step12=${STEP12_DIR}" \
  --output-dir "${OUTPUT_DIR}"
