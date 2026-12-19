#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19e_decoded_edge_guided_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${TRAIN_RUN:?Set TRAIN_RUN}"
: "${SAMPLE_RUN:?Set SAMPLE_RUN}"
: "${ORACLE_EVAL_RUN:?Set ORACLE_EVAL_RUN}"
: "${EVAL_RUN:?Set EVAL_RUN}"

"$PYTHON_BIN" "$STEP_DIR/scripts/audit_edge_generated_validation.py" \
  --sample-payload "$STEP_DIR/samples/$SAMPLE_RUN/step19e_generated_low32_validation.pt" \
  --sampling-summary "$STEP_DIR/samples/$SAMPLE_RUN/sampling_summary.json" \
  --edge-gate "$STEP_DIR/evaluation/$ORACLE_EVAL_RUN/EDGE_VISUAL_GATE.json" \
  --checkpoint "$STEP_DIR/outputs/$TRAIN_RUN/checkpoints/best.pt" \
  --output-dir "$STEP_DIR/evaluation/$EVAL_RUN" \
  --device "${DEVICE:-cuda}"
