#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

RUN_NAME="${RUN_NAME:-step19_contract_v1}"
HASH_MODE="${HASH_MODE:-full}"
OVERWRITE_ARGS=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then OVERWRITE_ARGS+=(--overwrite); fi

python code/ultra/19_external_anatomy_pretraining/scripts/audit_external_datasets.py \
  --run-name "$RUN_NAME" \
  --hash-mode "$HASH_MODE" \
  --seed "${SEED:-20260728}" \
  --external-val-fraction "${EXTERNAL_VAL_FRACTION:-0.10}" \
  "${OVERWRITE_ARGS[@]}"

