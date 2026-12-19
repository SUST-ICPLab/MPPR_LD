#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
RUN_NAME="${RUN_NAME:-step16b_smoke}" \
EPOCHS="${EPOCHS:-1}" PATIENCE="${PATIENCE:-1}" \
BATCH_SIZE="${BATCH_SIZE:-1}" GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-2}" \
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-2}" BASE_CHANNELS="${BASE_CHANNELS:-24}" \
DEVICE="${DEVICE:-cuda}" OVERWRITE="${OVERWRITE:-1}" \
bash code/ultra/16b_64_latent_diffusion/run_train.sh
