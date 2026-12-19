#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
CONDITIONED_LATENT_PATH="${CONDITIONED_LATENT_PATH:-code/ultra/16_label_conditioned_diffusion/conditioned_dataset/step16_conditioned_latents.pt}"
OUTPUT_DIR="${OUTPUT_DIR:-code/ultra/16_label_conditioned_diffusion/outputs}"
RUN_NAME="${RUN_NAME:-step16_hq_latent_ldm}"
EPOCHS="${EPOCHS:-600}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MODEL_CHANNELS="${MODEL_CHANNELS:-64}"
DEVICE="${DEVICE:-cuda}"

cd "$(dirname "$0")/../../.."

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

python code/step_12_lesion_aware_latent_diffusion/train_lesion_aware_latent_diffusion.py \
  --conditioned-latent-path "${CONDITIONED_LATENT_PATH}" \
  --output-dir "${OUTPUT_DIR}" \
  --run-name "${RUN_NAME}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --model-channels "${MODEL_CHANNELS}" \
  --device "${DEVICE}"
