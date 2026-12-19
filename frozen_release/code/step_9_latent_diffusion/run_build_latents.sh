#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
VAE_CHECKPOINT="${VAE_CHECKPOINT:-code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_9_latent_diffusion/latent_dataset}"
BATCH_SIZE="${BATCH_SIZE:-2}"
DEVICE="${DEVICE:-cuda}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

python code/step_9_latent_diffusion/build_latent_dataset.py \
  --vae-checkpoint "${VAE_CHECKPOINT}" \
  --output-dir "${OUTPUT_DIR}" \
  --datasets BONBID_HIE \
  --splits train \
  --batch-size "${BATCH_SIZE}" \
  --device "${DEVICE}" \
  --latent-source mu
