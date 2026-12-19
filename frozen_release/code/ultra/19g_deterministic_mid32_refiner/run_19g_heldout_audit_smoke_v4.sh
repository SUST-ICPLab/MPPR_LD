#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19g_deterministic_mid32_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${RUN_DIR:?Set RUN_DIR to the synced Step19G smoke directory}"
: "${OUTPUT_DIR:?Set OUTPUT_DIR for the heldout audit}"

"$PYTHON_BIN" "$STEP_DIR/scripts/audit_heldout_smoke_v4.py" \
  --run-dir "$RUN_DIR" \
  --output-dir "$OUTPUT_DIR" \
  --device "${DEVICE:-cuda}"
