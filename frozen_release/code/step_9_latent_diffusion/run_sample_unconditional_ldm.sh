#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
DIFFUSION_CHECKPOINT="${DIFFUSION_CHECKPOINT:-}"
DIFFUSION_OUTPUT_DIR="${DIFFUSION_OUTPUT_DIR:-code/step_9_latent_diffusion/outputs}"
VAE_CHECKPOINT="${VAE_CHECKPOINT:-result/step8-success/checkpoints/best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
SAMPLE_ROOT="${SAMPLE_ROOT:-code/step_9_latent_diffusion/samples}"
SAMPLE_NAME="${SAMPLE_NAME:-}"
NUM_SAMPLES="${NUM_SAMPLES:-8}"
DEVICE="${DEVICE:-cuda}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

CHECKPOINT_ARGS=()
if [[ -n "${DIFFUSION_CHECKPOINT}" ]]; then
  CHECKPOINT_ARGS+=(--diffusion-checkpoint "${DIFFUSION_CHECKPOINT}")
fi

OUTPUT_ARGS=()
if [[ -n "${OUTPUT_DIR}" ]]; then
  OUTPUT_ARGS+=(--output-dir "${OUTPUT_DIR}")
fi

python code/step_9_latent_diffusion/sample_unconditional_latent_diffusion.py \
  "${CHECKPOINT_ARGS[@]}" \
  --diffusion-output-dir "${DIFFUSION_OUTPUT_DIR}" \
  --vae-checkpoint "${VAE_CHECKPOINT}" \
  "${OUTPUT_ARGS[@]}" \
  --sample-root "${SAMPLE_ROOT}" \
  --sample-name "${SAMPLE_NAME}" \
  --num-samples "${NUM_SAMPLES}" \
  --device "${DEVICE}"
