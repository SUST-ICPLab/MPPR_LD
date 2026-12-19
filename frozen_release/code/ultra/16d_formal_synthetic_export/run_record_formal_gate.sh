#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
: "${DECISION:?Set DECISION=PASS or DECISION=FAIL}"
: "${REVIEWER:?Set REVIEWER to the reviewer name}"
: "${NOTE:?Set NOTE to a concise review conclusion}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

exec "${PYTHON_BIN}" code/ultra/16d_formal_synthetic_export/scripts/record_formal_synthetic_gate.py \
  --decision "${DECISION}" \
  --reviewer "${REVIEWER}" \
  --note "${NOTE}" \
  "$@"
