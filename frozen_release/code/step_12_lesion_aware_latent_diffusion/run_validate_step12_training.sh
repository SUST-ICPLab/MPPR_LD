#!/usr/bin/env bash
set -euo pipefail

RUN_DIR="${RUN_DIR:-}"
STEP12_ROOT="${STEP12_ROOT:-code/step_12_lesion_aware_latent_diffusion}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_12_lesion_aware_latent_diffusion/validation}"
EXPECTED_EPOCHS="${EXPECTED_EPOCHS:-600}"
WINDOW="${WINDOW:-100}"

RUN_ARGS=()
if [[ -n "${RUN_DIR}" ]]; then
  RUN_ARGS+=(--run-dir "${RUN_DIR}")
fi

python code/step_12_lesion_aware_latent_diffusion/validate_step12_training.py \
  "${RUN_ARGS[@]}" \
  --step12-root "${STEP12_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --expected-epochs "${EXPECTED_EPOCHS}" \
  --window "${WINDOW}"
