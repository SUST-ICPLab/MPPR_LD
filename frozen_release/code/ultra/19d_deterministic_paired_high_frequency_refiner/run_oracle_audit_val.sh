#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19d_deterministic_paired_high_frequency_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${SAMPLE_RUN:?Set SAMPLE_RUN}"
: "${RUN_NAME:?Set RUN_NAME}"

"$PYTHON_BIN" "$STEP_DIR/scripts/audit_oracle_validation.py" \
  --sample-payload "$STEP_DIR/samples/$SAMPLE_RUN/step19d_oracle_validation.pt" \
  --sampling-summary "$STEP_DIR/samples/$SAMPLE_RUN/sampling_summary.json" \
  --output-dir "$STEP_DIR/evaluation/$RUN_NAME" \
  --device "${DEVICE:-cuda}"
