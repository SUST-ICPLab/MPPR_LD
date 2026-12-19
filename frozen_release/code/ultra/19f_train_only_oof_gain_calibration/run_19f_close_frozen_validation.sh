#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19f_train_only_oof_gain_calibration"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${RUN_NAME:?Set RUN_NAME}"

"$PYTHON_BIN" "$STEP_DIR/scripts/close_frozen_validation.py"   --output-dir "$STEP_DIR/evaluation/$RUN_NAME"