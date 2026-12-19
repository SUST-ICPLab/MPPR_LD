#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

: "${DECISION:?Set DECISION=PASS or FAIL}"
: "${REVIEWER:?Set REVIEWER to the actual reviewer identity}"
: "${NOTE:?Set NOTE to a substantive visual-review conclusion}"

SEED="${SEED:-20260730}"
RUN_NAME="${RUN_NAME:-step19b_stage1_low16_seed${SEED}}"
SAMPLE_NAME="${SAMPLE_NAME:-${RUN_NAME}_val_ddim100_g1p5}"
AUDIT_NAME="${AUDIT_NAME:-${RUN_NAME}_val_gate}"
CHECKPOINT="${CHECKPOINT:-code/ultra/19b_external_anatomy_generation/outputs/${RUN_NAME}/checkpoints/best.pt}"
EVALUATION_DIR="code/ultra/19b_external_anatomy_generation/evaluation/$AUDIT_NAME"

python code/ultra/19b_external_anatomy_generation/scripts/record_stage1_gate.py \
  --decision "$DECISION" \
  --reviewer "$REVIEWER" \
  --note "$NOTE" \
  --checkpoint "$CHECKPOINT" \
  --sample-payload "code/ultra/19b_external_anatomy_generation/samples/$SAMPLE_NAME/stage1_validation_samples.pt" \
  --audit-summary "$EVALUATION_DIR/stage1_audit_summary.json" \
  --montage-sagittal "$EVALUATION_DIR/stage1_low16_sagittal.png" \
  --montage-coronal "$EVALUATION_DIR/stage1_low16_coronal.png" \
  --montage-axial "$EVALUATION_DIR/stage1_low16_axial.png" \
  --output "$EVALUATION_DIR/STAGE1_VISUAL_GATE.json"

