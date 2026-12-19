#!/usr/bin/env bash
set -euo pipefail

STEP10_DIR="${STEP10_DIR:-code/step_10_lesion_conditioned_latent_diffusion/samples/repeat_condition_003_subject028_small_lesion_20260623_175229}"
STEP11_DIR="${STEP11_DIR:-code/step_11_anatomy_conditioned_latent_diffusion/samples/step11_idx3_repeat8_full_20260623_185124}"
STEP12_DIR="${STEP12_DIR:-code/step_12_lesion_aware_latent_diffusion/samples/step12_idx3_repeat8_full}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_12_lesion_aware_latent_diffusion/evaluation/step10_step11_step12_idx3}"

python code/step_12_lesion_aware_latent_diffusion/compare_step10_step11_step12_samples.py \
  --sample "step10=${STEP10_DIR}" \
  --sample "step11=${STEP11_DIR}" \
  --sample "step12=${STEP12_DIR}" \
  --output-dir "${OUTPUT_DIR}"
