#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
: "${ASSET_ROOT:?Set ASSET_ROOT to the controlled original project root}"
: "${OUT_DIR:?Set OUT_DIR to a new PRIVATE directory outside this release}"
"${PYTHON_BIN:-python}" -B -u code/ultra/22_structure_repair/scripts/server_diagnosis.py \
  --asset-root "$ASSET_ROOT" --out "$OUT_DIR" --oracle-count "${ORACLE_COUNT:-4}"
