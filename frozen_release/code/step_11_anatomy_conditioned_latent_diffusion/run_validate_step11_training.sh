#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
RUN_DIR="${RUN_DIR:-}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_11_anatomy_conditioned_latent_diffusion/outputs}"
DATASET_SUMMARY="${DATASET_SUMMARY:-code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_condition_dataset_summary.json}"
VALIDATION_OUTPUT_DIR="${VALIDATION_OUTPUT_DIR:-code/step_11_anatomy_conditioned_latent_diffusion/outputs/validation}"
EXPECTED_EPOCHS="${EXPECTED_EPOCHS:-1000}"
WINDOW="${WINDOW:-100}"
RUN_NAME="${RUN_NAME:-step11_training_validation}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

RUN_ARGS=()
if [[ -n "${RUN_DIR}" ]]; then
  RUN_ARGS+=(--run-dir "${RUN_DIR}")
fi

python code/step_11_anatomy_conditioned_latent_diffusion/validate_step11_training.py \
  "${RUN_ARGS[@]}" \
  --output-dir "${OUTPUT_DIR}" \
  --dataset-summary "${DATASET_SUMMARY}" \
  --validation-output-dir "${VALIDATION_OUTPUT_DIR}" \
  --expected-epochs "${EXPECTED_EPOCHS}" \
  --window "${WINDOW}" \
  --run-name "${RUN_NAME}"
