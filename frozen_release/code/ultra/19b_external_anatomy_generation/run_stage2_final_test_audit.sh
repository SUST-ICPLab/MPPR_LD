#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
exec "$PYTHON_EXE" code/ultra/19b_external_anatomy_generation/scripts/audit_stage2_final_test.py --device "${DEVICE:-cuda}"
