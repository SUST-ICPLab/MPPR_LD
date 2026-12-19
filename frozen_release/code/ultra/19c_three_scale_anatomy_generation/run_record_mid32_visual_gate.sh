#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
SEED="${SEED:-20260734}"
GATE_NAME="${GATE_NAME:-step19c_mid32_q2_seed${SEED}_val_gate}"
python code/ultra/19c_three_scale_anatomy_generation/scripts/record_mid32_visual_gate.py \
  --training-seed "$SEED" \
  --audit-summary "code/ultra/19c_three_scale_anatomy_generation/evaluation/${GATE_NAME}/mid32_audit_summary.json" \
  --sagittal "code/ultra/19c_three_scale_anatomy_generation/evaluation/${GATE_NAME}/mid32_sagittal.png" \
  --coronal "code/ultra/19c_three_scale_anatomy_generation/evaluation/${GATE_NAME}/mid32_coronal.png" \
  --axial "code/ultra/19c_three_scale_anatomy_generation/evaluation/${GATE_NAME}/mid32_axial.png" \
  --output-dir "code/ultra/19c_three_scale_anatomy_generation/evaluation/${GATE_NAME}" \
  --decision "${DECISION:?Set DECISION=PASS or DECISION=FAIL after human review}" \
  --reviewer "${REVIEWER:?Set REVIEWER to the human reviewer identifier}" \
  --note "${NOTE:?Set NOTE to a substantive visual review note}" 
