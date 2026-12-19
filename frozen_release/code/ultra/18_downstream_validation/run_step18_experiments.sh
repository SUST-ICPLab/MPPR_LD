#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MANIFEST_RUN="${MANIFEST_RUN:-step18_holdout_20260718}"
SPLIT_NAME="${SPLIT_NAME:-holdout}"
RUN_NAME="${RUN_NAME:-step18_primary_20260718}"
EXPERIMENT_GROUPS="${EXPERIMENT_GROUPS:-${STEP18_GROUPS:-real_only,traditional,copy_paste,step13}}"
SEEDS="${SEEDS:-20260718,20260719,20260720}"
EPOCHS="${EPOCHS:-200}"
PATIENCE="${PATIENCE:-30}"
BATCH_SIZE="${BATCH_SIZE:-1}"
BASE_CHANNELS="${BASE_CHANNELS:-8}"
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-64}"
LEARNING_RATE="${LEARNING_RATE:-2e-4}"
DEVICE="${DEVICE:-cuda}"
RESUME="${RESUME:-0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

MANIFEST_DIR="code/ultra/18_downstream_validation/datasets/${MANIFEST_RUN}/${SPLIT_NAME}"
OUTPUT_DIR="code/ultra/18_downstream_validation/outputs/${RUN_NAME}"
SUMMARY_DIR="code/ultra/18_downstream_validation/evaluation/${RUN_NAME}"
ARGS=(
  --manifest-dir "${MANIFEST_DIR}"
  --output-dir "${OUTPUT_DIR}"
  --summary-dir "${SUMMARY_DIR}"
  --groups "${EXPERIMENT_GROUPS}"
  --seeds "${SEEDS}"
  --epochs "${EPOCHS}"
  --patience "${PATIENCE}"
  --batch-size "${BATCH_SIZE}"
  --base-channels "${BASE_CHANNELS}"
  --steps-per-epoch "${STEPS_PER_EPOCH}"
  --learning-rate "${LEARNING_RATE}"
  --device "${DEVICE}"
)
if [[ "${RESUME}" == "1" ]]; then
  ARGS+=(--resume)
fi

"${PYTHON_BIN}" code/ultra/18_downstream_validation/scripts/run_step18_experiments.py "${ARGS[@]}"
echo "[done] Step18 outputs: ${OUTPUT_DIR}"
echo "[done] Step18 evaluation: ${SUMMARY_DIR}"
