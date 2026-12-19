#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

: "${DECISION:?Set DECISION=PASS or FAIL}"
: "${REVIEWER:?Set REVIEWER to the actual reviewer identity}"
: "${NOTE:?Set NOTE to a substantive visual-review conclusion}"

OOF_NAME="${OOF_NAME:-step19b_stage1_crossfit_v1}"
AUDIT_NAME="${AUDIT_NAME:-step19b_stage1_crossfit_oof_gate}"
OOF_DIR="code/ultra/19b_external_anatomy_generation/oof/$OOF_NAME"
AUDIT_DIR="code/ultra/19b_external_anatomy_generation/evaluation/$AUDIT_NAME"

python code/ultra/19b_external_anatomy_generation/scripts/record_stage1_oof_gate.py \
  --decision "$DECISION" \
  --reviewer "$REVIEWER" \
  --note "$NOTE" \
  --oof-payload "$OOF_DIR/stage1_train_oof_low.pt" \
  --audit-summary "$AUDIT_DIR/stage1_oof_audit_summary.json" \
  --montage-sagittal "$AUDIT_DIR/stage1_oof_sagittal.png" \
  --montage-coronal "$AUDIT_DIR/stage1_oof_coronal.png" \
  --montage-axial "$AUDIT_DIR/stage1_oof_axial.png" \
  --promotion code/ultra/19b_external_anatomy_generation/evaluation/STAGE1_TWO_SEED_PROMOTION.json \
  --output "$AUDIT_DIR/OOF_VISUAL_GATE.json"
