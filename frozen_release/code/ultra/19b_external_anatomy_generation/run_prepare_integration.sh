#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
args=(code/ultra/19b_external_anatomy_generation/scripts/prepare_integration.py \
  --promotion "${PROMOTION:-code/ultra/19_external_anatomy_pretraining/evaluation/STEP19_PHASE_A_TWO_SEED_PROMOTION.json}" \
  --source-checkpoint "${SOURCE_CHECKPOINT:-code/ultra/19_external_anatomy_pretraining/outputs/step19_bonbid_transfer_seed20260729/best.pt}" \
  --output-dir "${OUTPUT_DIR:-code/ultra/19b_external_anatomy_generation/integration}")
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
