#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

: "${DECISION:?Set DECISION=PASS or FAIL}"
: "${REVIEWER:?Set REVIEWER to the actual reviewer identity}"
: "${NOTE:?Set NOTE to a substantive oracle/end-to-end three-view conclusion}"

SEED="${SEED:-20260726}"
RUN_NAME="${RUN_NAME:-step16c_stage2_qres64_bc40_seed${SEED}}"
SAMPLE_NAME="${SAMPLE_NAME:-${RUN_NAME}_val_ddim100_g1p0}"
AUDIT_NAME="${AUDIT_NAME:-${RUN_NAME}_val_gate}"
ROOT="code/ultra/16c_multiscale_latent_diffusion"

python "$ROOT/scripts/record_stage2_gate.py" \
  --decision "$DECISION" \
  --reviewer "$REVIEWER" \
  --note "$NOTE" \
  --checkpoint "$ROOT/outputs/$RUN_NAME/checkpoints/best.pt" \
  --sample-payload "$ROOT/samples/$SAMPLE_NAME/stage2_validation_samples.pt" \
  --audit-summary "$ROOT/evaluation/$AUDIT_NAME/stage2_audit_summary.json" \
  --montage-sagittal "$ROOT/evaluation/$AUDIT_NAME/stage2_sagittal.png" \
  --montage-coronal "$ROOT/evaluation/$AUDIT_NAME/stage2_coronal.png" \
  --montage-axial "$ROOT/evaluation/$AUDIT_NAME/stage2_axial.png" \
  --output "$ROOT/evaluation/$AUDIT_NAME/STAGE2_VISUAL_GATE.json"
