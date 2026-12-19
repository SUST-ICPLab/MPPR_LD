#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19d_deterministic_paired_high_frequency_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${EVAL_RUN:?Set EVAL_RUN}"
: "${DECISION:?Set DECISION to PASS or FAIL}"
: "${REVIEWER:?Set REVIEWER}"
: "${NOTE:?Set NOTE to a substantive three-view review of at least 80 characters}"

"$PYTHON_BIN" "$STEP_DIR/scripts/record_oracle_visual_gate.py" \
  --audit-summary "$STEP_DIR/evaluation/$EVAL_RUN/step19d_oracle_audit_summary.json" \
  --output "$STEP_DIR/evaluation/$EVAL_RUN/ORACLE_VISUAL_GATE.json" \
  --decision "$DECISION" \
  --reviewer "$REVIEWER" \
  --note "$NOTE"
