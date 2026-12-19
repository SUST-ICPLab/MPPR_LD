#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
DECISION="${DECISION:?Set DECISION=PASS or FAIL}"
REVIEWER="${REVIEWER:?Set REVIEWER identity}"
NOTE="${NOTE:?Set NOTE to at least 80 characters}"
cd "$(dirname "$0")/../../.."
exec "$PYTHON_EXE" code/ultra/19b_external_anatomy_generation/scripts/record_stage2_final_test_gate.py \
  --decision "$DECISION" --reviewer "$REVIEWER" --note "$NOTE"
