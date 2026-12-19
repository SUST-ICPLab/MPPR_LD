#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
DECISION="${DECISION:?DECISION=PASS or FAIL is required after visual review}"
REVIEWER="${REVIEWER:?REVIEWER is required}"
NOTE="${NOTE:?NOTE is required}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/16c_multiscale_latent_diffusion/scripts/record_manual_gate.py
  --gate support_visual
  --decision "$DECISION"
  --dataset "${DATASET:-code/ultra/16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt}"
  --evidence "${EVIDENCE:-code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/anatomical_support_train_only_montage.png}"
  --numeric-audit "${NUMERIC_AUDIT:-code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/audit_summary.json}"
  --reviewer "$REVIEWER"
  --note "$NOTE"
  --output "${OUTPUT:-code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/SUPPORT_VISUAL_GATE.json}"
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
