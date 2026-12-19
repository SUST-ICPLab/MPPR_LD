#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

: "${DECISION:?Set DECISION=PASS or FAIL}"
: "${REVIEWER:?Set REVIEWER to the actual reviewer identity}"
: "${NOTE:?Set NOTE to a substantive visual-review conclusion}"

SEED="${SEED:-20260724}"
RUN_NAME="${RUN_NAME:-step16c_stage1_low16_seed${SEED}}"
SAMPLE_NAME="${SAMPLE_NAME:-${RUN_NAME}_val_ddim100_g1p5}"
AUDIT_NAME="${AUDIT_NAME:-${RUN_NAME}_val_gate}"
CHECKPOINT="${CHECKPOINT:-code/ultra/16c_multiscale_latent_diffusion/outputs/${RUN_NAME}/checkpoints/best.pt}"
EVALUATION_DIR="code/ultra/16c_multiscale_latent_diffusion/evaluation/$AUDIT_NAME"

python code/ultra/16c_multiscale_latent_diffusion/scripts/record_stage1_gate.py \
  --decision "$DECISION" \
  --reviewer "$REVIEWER" \
  --note "$NOTE" \
  --checkpoint "$CHECKPOINT" \
  --sample-payload "code/ultra/16c_multiscale_latent_diffusion/samples/$SAMPLE_NAME/stage1_validation_samples.pt" \
  --audit-summary "$EVALUATION_DIR/stage1_audit_summary.json" \
  --montage-sagittal "$EVALUATION_DIR/stage1_low16_sagittal.png" \
  --montage-coronal "$EVALUATION_DIR/stage1_low16_coronal.png" \
  --montage-axial "$EVALUATION_DIR/stage1_low16_axial.png" \
  --output "$EVALUATION_DIR/STAGE1_VISUAL_GATE.json"

