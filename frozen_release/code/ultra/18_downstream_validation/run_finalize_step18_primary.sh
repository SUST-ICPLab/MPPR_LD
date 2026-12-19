#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_NAME="${RUN_NAME:-step18_primary_step16c_final}"
CLOSURE_NAME="${CLOSURE_NAME:-step18_primary_step16c_final_closure}"
MANIFEST_RUN="${MANIFEST_RUN:-step18_step16c_final}"

"${PYTHON_BIN}" code/ultra/18_downstream_validation/scripts/finalize_step18_primary.py \
  --run-root "code/ultra/18_downstream_validation/outputs/${RUN_NAME}" \
  --primary-evaluation "code/ultra/18_downstream_validation/evaluation/${RUN_NAME}" \
  --manifest-dir "code/ultra/18_downstream_validation/datasets/${MANIFEST_RUN}/holdout" \
  --formal-gate "code/ultra/16d_formal_synthetic_export/evaluation/step16d_formal_train56_v1_gate/FORMAL_SYNTHETIC_GATE.json" \
  --output-dir "code/ultra/18_downstream_validation/evaluation/${CLOSURE_NAME}"
