#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
CONDITIONED_LATENT_PATH="${CONDITIONED_LATENT_PATH:-code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_12_lesion_aware_latent_diffusion/outputs}"
RUN_NAME="${RUN_NAME:-}"
OVERWRITE="${OVERWRITE:-0}"

EPOCHS="${EPOCHS:-600}"
SAVE_EVERY="${SAVE_EVERY:-25}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MODEL_CHANNELS="${MODEL_CHANNELS:-64}"
TIME_DIM="${TIME_DIM:-256}"
TIMESTEPS="${TIMESTEPS:-1000}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
CONDITION_DROPOUT="${CONDITION_DROPOUT:-0.05}"
FOREGROUND_DROPOUT="${FOREGROUND_DROPOUT:-0.10}"
LESION_CONDITION_SCALE="${LESION_CONDITION_SCALE:-2.0}"
FOREGROUND_CONDITION_SCALE="${FOREGROUND_CONDITION_SCALE:-0.5}"
LESION_LOSS_WEIGHT="${LESION_LOSS_WEIGHT:-3.0}"
FOREGROUND_LOSS_WEIGHT="${FOREGROUND_LOSS_WEIGHT:-0.25}"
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

python code/step_12_lesion_aware_latent_diffusion/train_lesion_aware_latent_diffusion.py \
  --conditioned-latent-path "${CONDITIONED_LATENT_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --epochs "${EPOCHS}" \
  --save-every "${SAVE_EVERY}" \
  --batch-size "${BATCH_SIZE}" \
  --model-channels "${MODEL_CHANNELS}" \
  --time-dim "${TIME_DIM}" \
  --timesteps "${TIMESTEPS}" \
  --learning-rate "${LEARNING_RATE}" \
  --condition-dropout "${CONDITION_DROPOUT}" \
  --foreground-dropout "${FOREGROUND_DROPOUT}" \
  --lesion-condition-scale "${LESION_CONDITION_SCALE}" \
  --foreground-condition-scale "${FOREGROUND_CONDITION_SCALE}" \
  --lesion-loss-weight "${LESION_LOSS_WEIGHT}" \
  --foreground-loss-weight "${FOREGROUND_LOSS_WEIGHT}" \
  --device "${DEVICE}" \
  "${RUN_ARGS[@]}" \
  "${OVERWRITE_ARGS[@]}"
