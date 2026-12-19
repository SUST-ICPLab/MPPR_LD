#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

GATE="code/ultra/16d_formal_synthetic_export/evaluation/step16d_formal_train56_v1_gate/FORMAL_SYNTHETIC_GATE.json"
STEP18_GENERATED_CONFIG="${STEP18_GENERATED_CONFIG:-code/ultra/18_downstream_validation/datasets/generated/step18_train_conditions_final/sampling_config.json}"
if [[ ! -f "${GATE}" ]]; then
  echo "[blocked] missing formal PASS/FAIL gate: ${GATE}" >&2
  exit 1
fi
if [[ ! -f "${STEP18_GENERATED_CONFIG}" ]]; then
  echo "[blocked] missing frozen Step13 baseline config: ${STEP18_GENERATED_CONFIG}" >&2
  exit 1
fi

RUN_NAME="${RUN_NAME:-step18_step16c_final}" \
FIXED_SUBJECT_SPLIT="${FIXED_SUBJECT_SPLIT:-code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv}" \
STEP16C_CONFIG="${STEP16C_CONFIG:-code/ultra/16d_formal_synthetic_export/outputs/step16d_formal_train56_v1/sampling_config.json}" \
STEP18_GENERATED_CONFIG="${STEP18_GENERATED_CONFIG}" \
REQUIRED_GROUPS="real_only,traditional,copy_paste,step13,step16c" \
SEED="${SEED:-20260718}" \
FOLDS=1 \
SYNTHETIC_RATIO="${SYNTHETIC_RATIO:-1.0}" \
bash code/ultra/18_downstream_validation/run_build_step18_manifests.sh
