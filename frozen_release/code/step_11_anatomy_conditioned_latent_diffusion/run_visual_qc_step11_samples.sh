#!/usr/bin/env bash
set -euo pipefail

SAMPLE_DIRS="${SAMPLE_DIRS:-code/step_11_anatomy_conditioned_latent_diffusion/samples/step11_full_best_first8_20260623_185030 code/step_11_anatomy_conditioned_latent_diffusion/samples/step11_idx0_repeat8_full_20260623_185057 code/step_11_anatomy_conditioned_latent_diffusion/samples/step11_idx3_repeat8_full_20260623_185124 code/step_11_anatomy_conditioned_latent_diffusion/samples/step11_zero_repeat8_20260623_185145}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_11_anatomy_conditioned_latent_diffusion/samples/qc_summary}"
MAX_SAMPLES="${MAX_SAMPLES:-4}"

python code/step_11_anatomy_conditioned_latent_diffusion/visual_qc_step11_samples.py \
  --sample-dirs ${SAMPLE_DIRS} \
  --output-dir "${OUTPUT_DIR}" \
  --max-samples "${MAX_SAMPLES}"
