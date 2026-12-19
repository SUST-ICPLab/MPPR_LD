#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
exec "$PYTHON_EXE" code/ultra/19c_three_scale_anatomy_generation/scripts/audit_mid32_smoke.py \
  --run-name "${RUN_NAME:-step19c_mid32_q2_smoke}" \
  --audit-dir "${AUDIT_DIR:-code/ultra/19c_three_scale_anatomy_generation/audit/mid32_smoke}"
