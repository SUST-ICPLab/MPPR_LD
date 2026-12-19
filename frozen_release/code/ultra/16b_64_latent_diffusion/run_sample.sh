#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
DIFFUSION_CHECKPOINT="${DIFFUSION_CHECKPOINT:?DIFFUSION_CHECKPOINT is required}"
SAMPLE_NAME="${SAMPLE_NAME:-step16b_val_sample}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/16b_64_latent_diffusion/scripts/sample_diffusion.py
  --diffusion-checkpoint "$DIFFUSION_CHECKPOINT"
  --conditioned-dataset "${CONDITIONED_DATASET:-code/ultra/16b_64_latent_diffusion/conditioned_dataset/step16b_conditions_only.pt}"
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt}"
  --output-dir "${OUTPUT_DIR:-code/ultra/16b_64_latent_diffusion/samples/$SAMPLE_NAME}"
  --split "${SPLIT:-val}"
  --subject-ids "${SUBJECT_IDS:-}"
  --samples-per-condition "${SAMPLES_PER_CONDITION:-1}"
  --ddim-steps "${DDIM_STEPS:-50}"
  --guidance-scale "${GUIDANCE_SCALE:-1.5}"
  --seed "${SEED:-20260723}"
  --device "${DEVICE:-cuda}"
)
if [[ "${ALLOW_TEST:-0}" == "1" ]]; then args+=(--allow-test); fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
if [[ "${NO_AMP:-0}" == "1" ]]; then args+=(--no-amp); fi
exec "$PYTHON_EXE" "${args[@]}"
