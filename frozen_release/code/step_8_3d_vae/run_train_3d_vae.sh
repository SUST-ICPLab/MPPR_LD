#!/usr/bin/env bash
set -euo pipefail

# Run this script from Git Bash, WSL, Linux, or a server shell.
# Edit the variables below before launching a new experiment.

MODE="${MODE:-smoke}"  # smoke or train
CONDA_ENV="${CONDA_ENV:-}"  # optional, e.g. my_mri_env

DATASETS="${DATASETS:-BONBID_HIE}"
SPLITS="${SPLITS:-train}"
TARGET_SHAPE="${TARGET_SHAPE:-128,128,128}"
OUTPUT_DIR="${OUTPUT_DIR:-code/step_8_3d_vae/outputs}"
RUN_NAME="${RUN_NAME:-}"
OVERWRITE="${OVERWRITE:-0}"

EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_WORKERS="${NUM_WORKERS:-0}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
KL_WEIGHT="${KL_WEIGHT:-1e-4}"
BASE_CHANNELS="${BASE_CHANNELS:-16}"
LATENT_CHANNELS="${LATENT_CHANNELS:-8}"
VAL_FRACTION="${VAL_FRACTION:-0.15}"
SEED="${SEED:-20260617}"
DEVICE="${DEVICE:-cuda}"
SAVE_EVERY="${SAVE_EVERY:-5}"
MAX_RECON_CASES="${MAX_RECON_CASES:-4}"

SMOKE_LIMIT_CASES="${SMOKE_LIMIT_CASES:-4}"
SMOKE_EPOCHS="${SMOKE_EPOCHS:-1}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  # Works after conda has been initialized in the current shell.
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

if [[ "${MODE}" == "smoke" ]]; then
  EPOCHS="${SMOKE_EPOCHS}"
  LIMIT_ARGS=(--limit-cases "${SMOKE_LIMIT_CASES}")
elif [[ "${MODE}" == "train" ]]; then
  LIMIT_ARGS=()
else
  echo "MODE must be smoke or train, got: ${MODE}" >&2
  exit 2
fi

RUN_ARGS=()
if [[ -n "${RUN_NAME}" ]]; then
  RUN_ARGS+=(--run-name "${RUN_NAME}")
fi
if [[ "${OVERWRITE}" == "1" || "${OVERWRITE}" == "true" ]]; then
  RUN_ARGS+=(--overwrite)
fi

python code/step_8_3d_vae/train_3d_vae.py \
  --datasets "${DATASETS}" \
  --splits "${SPLITS}" \
  --target-shape "${TARGET_SHAPE}" \
  --output-dir "${OUTPUT_DIR}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --learning-rate "${LEARNING_RATE}" \
  --kl-weight "${KL_WEIGHT}" \
  --base-channels "${BASE_CHANNELS}" \
  --latent-channels "${LATENT_CHANNELS}" \
  --val-fraction "${VAL_FRACTION}" \
  --seed "${SEED}" \
  --device "${DEVICE}" \
  --save-every "${SAVE_EVERY}" \
  --max-recon-cases "${MAX_RECON_CASES}" \
  "${RUN_ARGS[@]}" \
  "${LIMIT_ARGS[@]}"
