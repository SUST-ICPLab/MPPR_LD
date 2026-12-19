#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
LATENT_PATH="${LATENT_PATH:-code/step_9_latent_diffusion/latent_dataset/latents.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_9_latent_diffusion/outputs}"
RUN_NAME="${RUN_NAME:-}"
OVERWRITE="${OVERWRITE:-0}"

EPOCHS="${EPOCHS:-1000}"
SAVE_EVERY="${SAVE_EVERY:-50}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MODEL_CHANNELS="${MODEL_CHANNELS:-64}"
TIME_DIM="${TIME_DIM:-256}"
TIMESTEPS="${TIMESTEPS:-1000}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
DEVICE="${DEVICE:-cuda}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

OVERWRITE_ARGS=()
if [[ "${OVERWRITE}" == "1" || "${OVERWRITE}" == "true" ]]; then
  OVERWRITE_ARGS+=(--overwrite)
fi

RUN_ARGS=()
if [[ -n "${RUN_NAME}" ]]; then
  RUN_ARGS+=(--run-name "${RUN_NAME}")
fi

python code/step_9_latent_diffusion/train_unconditional_latent_diffusion.py \
  --latent-path "${LATENT_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --epochs "${EPOCHS}" \
  --save-every "${SAVE_EVERY}" \
  --batch-size "${BATCH_SIZE}" \
  --model-channels "${MODEL_CHANNELS}" \
  --time-dim "${TIME_DIM}" \
  --timesteps "${TIMESTEPS}" \
  --learning-rate "${LEARNING_RATE}" \
  --device "${DEVICE}" \
  "${RUN_ARGS[@]}" \
  "${OVERWRITE_ARGS[@]}"
