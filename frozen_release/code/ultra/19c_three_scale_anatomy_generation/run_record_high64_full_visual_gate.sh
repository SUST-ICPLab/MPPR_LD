#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."

: "${REVIEWER_ID:?Set REVIEWER_ID to the real reviewer name or stable audit ID.}"

exec "$PYTHON_EXE" code/ultra/19c_three_scale_anatomy_generation/scripts/record_high64_full_visual_gate.py \
  --decision "${DECISION:-FAIL}" \
  --reviewer "$REVIEWER_ID" \
  --note "${NOTE:-Decoded full-chain validation images show excessive within-condition anatomical and appearance divergence across replicates. High64 restores gradient energy but does not reliably preserve neonatal anatomy; numeric PASS is therefore insufficient and the current full chain is visually rejected.}" \
  ${OVERWRITE:+--overwrite}
