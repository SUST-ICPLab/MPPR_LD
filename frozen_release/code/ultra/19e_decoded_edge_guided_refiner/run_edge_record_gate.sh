#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19e_decoded_edge_guided_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${EVAL_RUN:?Set EVAL_RUN}"
: "${DECISION:?Set DECISION}"
: "${REVIEWER:?Set REVIEWER}"
: "${NOTE:?Set NOTE}"

"$PYTHON_BIN" "$STEP_DIR/scripts/record_edge_visual_gate.py" \
  --audit-summary "$STEP_DIR/evaluation/$EVAL_RUN/step19e_oracle_audit_summary.json" \
  --output "$STEP_DIR/evaluation/$EVAL_RUN/EDGE_VISUAL_GATE.json" \
  --decision "$DECISION" \
  --reviewer "$REVIEWER" \
  --note "$NOTE"
