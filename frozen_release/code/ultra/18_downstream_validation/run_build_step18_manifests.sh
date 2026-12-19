#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_NAME="${RUN_NAME:-step18_holdout_20260718}"
FIXED_SUBJECT_SPLIT="${FIXED_SUBJECT_SPLIT:-}"
SEED="${SEED:-20260718}"
FOLDS="${FOLDS:-1}"
SYNTHETIC_RATIO="${SYNTHETIC_RATIO:-1.0}"
STEP13_CONFIG="${STEP13_CONFIG:-}"
STEP18_GENERATED_CONFIG="${STEP18_GENERATED_CONFIG:-}"
STEP16C_CONFIG="${STEP16C_CONFIG:-}"
UPGRADED_CONFIG="${UPGRADED_CONFIG:-}"
REQUIRED_GROUPS="${REQUIRED_GROUPS:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

OUTPUT_DIR="code/ultra/18_downstream_validation/datasets/${RUN_NAME}"
ARGS=(
  --output-dir "${OUTPUT_DIR}"
  --seed "${SEED}"
  --folds "${FOLDS}"
  --synthetic-ratio "${SYNTHETIC_RATIO}"
)
if [[ -n "${STEP13_CONFIG}" ]]; then
  ARGS+=(--step13-config "${STEP13_CONFIG}")
fi
if [[ -n "${FIXED_SUBJECT_SPLIT}" ]]; then
  ARGS+=(--fixed-subject-split "${FIXED_SUBJECT_SPLIT}")
fi
if [[ -n "${STEP18_GENERATED_CONFIG}" ]]; then
  ARGS+=(--step18-generated-config "${STEP18_GENERATED_CONFIG}")
fi
if [[ -n "${STEP16C_CONFIG}" ]]; then
  ARGS+=(--step16c-config "${STEP16C_CONFIG}")
fi
if [[ -n "${UPGRADED_CONFIG}" ]]; then
  ARGS+=(--upgraded-config "${UPGRADED_CONFIG}")
fi
if [[ -n "${REQUIRED_GROUPS}" ]]; then
  ARGS+=(--required-groups "${REQUIRED_GROUPS}")
fi
"${PYTHON_BIN}" code/ultra/18_downstream_validation/scripts/build_experiment_manifests.py "${ARGS[@]}"

echo "[done] Step18 manifests: ${OUTPUT_DIR}"
