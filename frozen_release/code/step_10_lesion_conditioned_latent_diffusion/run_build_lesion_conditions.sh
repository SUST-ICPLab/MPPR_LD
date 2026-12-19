#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
LATENT_PATH="${LATENT_PATH:-code/step_9_latent_diffusion/latent_dataset/latents.pt}"
DATA_ROOT="${DATA_ROOT:-data-new}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_10_lesion_conditioned_latent_diffusion/lesion_conditioned_dataset}"
CONDITION_THRESHOLD="${CONDITION_THRESHOLD:-0.05}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

python code/step_10_lesion_conditioned_latent_diffusion/build_lesion_condition_dataset.py \
  --latent-path "${LATENT_PATH}" \
  --data-root "${DATA_ROOT}" \
  --output-dir "${OUTPUT_DIR}" \
  --condition-threshold "${CONDITION_THRESHOLD}"
