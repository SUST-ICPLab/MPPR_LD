#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
DIFFUSION_CHECKPOINT="${DIFFUSION_CHECKPOINT:-}"
DIFFUSION_OUTPUT_DIR="${DIFFUSION_OUTPUT_DIR:-code/step_10_lesion_conditioned_latent_diffusion/outputs}"
CONDITIONED_LATENT_PATH="${CONDITIONED_LATENT_PATH:-code/step_10_lesion_conditioned_latent_diffusion/lesion_conditioned_dataset/lesion_conditioned_latents.pt}"
CONDITION_INDICES="${CONDITION_INDICES:-}"
CONDITION_MASK="${CONDITION_MASK:-}"
ZERO_CONDITION="${ZERO_CONDITION:-0}"
VAE_CHECKPOINT="${VAE_CHECKPOINT:-result/step8-success/checkpoints/best.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
SAMPLE_ROOT="${SAMPLE_ROOT:-code/step_10_lesion_conditioned_latent_diffusion/samples}"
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

CONDITION_ARGS=()
if [[ -n "${CONDITION_INDICES}" ]]; then
  CONDITION_ARGS+=(--condition-indices "${CONDITION_INDICES}")
fi
if [[ -n "${CONDITION_MASK}" ]]; then
  CONDITION_ARGS+=(--condition-mask "${CONDITION_MASK}")
fi
if [[ "${ZERO_CONDITION}" == "1" || "${ZERO_CONDITION}" == "true" ]]; then
  CONDITION_ARGS+=(--zero-condition)
fi

python code/step_10_lesion_conditioned_latent_diffusion/sample_lesion_conditioned_latent_diffusion.py \
  "${CHECKPOINT_ARGS[@]}" \
  --diffusion-output-dir "${DIFFUSION_OUTPUT_DIR}" \
  --conditioned-latent-path "${CONDITIONED_LATENT_PATH}" \
  "${CONDITION_ARGS[@]}" \
  --vae-checkpoint "${VAE_CHECKPOINT}" \
  "${OUTPUT_ARGS[@]}" \
  --sample-root "${SAMPLE_ROOT}" \
  --sample-name "${SAMPLE_NAME}" \
  --num-samples "${NUM_SAMPLES}" \
  --device "${DEVICE}"
