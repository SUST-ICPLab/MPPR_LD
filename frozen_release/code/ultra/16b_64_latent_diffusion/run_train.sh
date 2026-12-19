#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
RUN_NAME="${RUN_NAME:-step16b_c2s64_ldm}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/16b_64_latent_diffusion/scripts/train_diffusion.py
  --conditioned-dataset "${CONDITIONED_DATASET:-code/ultra/16b_64_latent_diffusion/conditioned_dataset/step16b_conditioned_latents.pt}"
  --output-dir "${OUTPUT_DIR:-code/ultra/16b_64_latent_diffusion/outputs}"
  --run-name "$RUN_NAME"
  --epochs "${EPOCHS:-600}"
  --patience "${PATIENCE:-60}"
  --batch-size "${BATCH_SIZE:-1}"
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-4}"
  --steps-per-epoch "${STEPS_PER_EPOCH:-0}"
  --base-channels "${BASE_CHANNELS:-24}"
  --time-dim "${TIME_DIM:-192}"
  --learning-rate "${LEARNING_RATE:-0.0001}"
  --timesteps "${TIMESTEPS:-1000}"
  --condition-dropout "${CONDITION_DROPOUT:-0.10}"
  --foreground-dropout "${FOREGROUND_DROPOUT:-0.05}"
  --lesion-loss-weight "${LESION_LOSS_WEIGHT:-3.0}"
  --foreground-loss-weight "${FOREGROUND_LOSS_WEIGHT:-0.25}"
  --ema-decay "${EMA_DECAY:-0.999}"
  --seed "${SEED:-20260723}"
  --validation-noise-seed "${VALIDATION_NOISE_SEED:-20260723}"
  --num-workers "${NUM_WORKERS:-0}"
  --device "${DEVICE:-cuda}"
)
if [[ "${NO_AMP:-0}" == "1" ]]; then args+=(--no-amp); fi
if [[ "${NO_ACTIVATION_CHECKPOINTING:-0}" == "1" ]]; then args+=(--no-activation-checkpointing); fi
if [[ "${NON_DETERMINISTIC:-0}" == "1" ]]; then args+=(--non-deterministic); fi
if [[ "${RESUME:-0}" == "1" ]]; then args+=(--resume); fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
