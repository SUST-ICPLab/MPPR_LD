#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
DIFFUSION_CHECKPOINT="${DIFFUSION_CHECKPOINT:-}"
DIFFUSION_OUTPUT_DIR="${DIFFUSION_OUTPUT_DIR:-code/ultra/16_label_conditioned_diffusion/outputs}"
CONDITIONED_LATENT_PATH="${CONDITIONED_LATENT_PATH:-code/ultra/16_label_conditioned_diffusion/conditioned_dataset/step16_conditioned_latents.pt}"
CONDITION_INDICES="${CONDITION_INDICES:-}"
CONDITION_MODE="${CONDITION_MODE:-full}"
ZERO_CONDITION="${ZERO_CONDITION:-0}"
AUTOENCODER_CHECKPOINT="${AUTOENCODER_CHECKPOINT:-code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24/checkpoints/best.pt}"
SAMPLE_ROOT="${SAMPLE_ROOT:-code/ultra/16_label_conditioned_diffusion/samples}"
SAMPLE_NAME="${SAMPLE_NAME:-}"
NUM_SAMPLES="${NUM_SAMPLES:-8}"
SEED="${SEED:-}"
DEVICE="${DEVICE:-cuda}"

cd "$(dirname "$0")/../../.."

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

CHECKPOINT_ARGS=()
if [[ -n "${DIFFUSION_CHECKPOINT}" ]]; then
  CHECKPOINT_ARGS+=(--diffusion-checkpoint "${DIFFUSION_CHECKPOINT}")
fi

CONDITION_ARGS=(--condition-mode "${CONDITION_MODE}")
if [[ -n "${CONDITION_INDICES}" ]]; then
  CONDITION_ARGS+=(--condition-indices "${CONDITION_INDICES}")
fi
if [[ "${ZERO_CONDITION}" == "1" || "${ZERO_CONDITION}" == "true" ]]; then
  CONDITION_ARGS+=(--zero-condition)
fi

SEED_ARGS=()
if [[ -n "${SEED}" ]]; then
  SEED_ARGS+=(--seed "${SEED}")
fi

python code/ultra/16_label_conditioned_diffusion/scripts/sample_step16_hq_latent_diffusion.py \
  "${CHECKPOINT_ARGS[@]}" \
  --diffusion-output-dir "${DIFFUSION_OUTPUT_DIR}" \
  --conditioned-latent-path "${CONDITIONED_LATENT_PATH}" \
  "${CONDITION_ARGS[@]}" \
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT}" \
  --sample-root "${SAMPLE_ROOT}" \
  --sample-name "${SAMPLE_NAME}" \
  --num-samples "${NUM_SAMPLES}" \
  "${SEED_ARGS[@]}" \
  --device "${DEVICE}"
