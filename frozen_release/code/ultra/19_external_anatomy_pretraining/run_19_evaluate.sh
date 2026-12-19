#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

CONTRACT_RUN="${CONTRACT_RUN:-step19_contract_v1}"
SEED="${SEED:-20260728}"
SCRATCH_RUN="${SCRATCH_RUN:-step19_bonbid_scratch_seed${SEED}}"
TRANSFER_RUN="${TRANSFER_RUN:-step19_bonbid_transfer_seed${SEED}}"
RUN_NAME="${RUN_NAME:-step19_transfer_ablation_seed${SEED}_val}"
EXTRA_ARGS=()
if [[ "${OVERWRITE:-0}" == "1" ]]; then EXTRA_ARGS+=(--overwrite); fi

python code/ultra/19_external_anatomy_pretraining/scripts/evaluate_transfer_ablation.py \
  --run-name "$RUN_NAME" \
  --scratch-checkpoint "code/ultra/19_external_anatomy_pretraining/outputs/$SCRATCH_RUN/best.pt" \
  --transfer-checkpoint "code/ultra/19_external_anatomy_pretraining/outputs/$TRANSFER_RUN/best.pt" \
  --manifest "code/ultra/19_external_anatomy_pretraining/audit/$CONTRACT_RUN/canonical_manifest.csv" \
  --bootstrap-iterations "${BOOTSTRAP_ITERATIONS:-10000}" \
  --num-workers "${NUM_WORKERS:-0}" \
  --seed "$SEED" \
  --device "${DEVICE:-cuda}" \
  "${EXTRA_ARGS[@]}"

