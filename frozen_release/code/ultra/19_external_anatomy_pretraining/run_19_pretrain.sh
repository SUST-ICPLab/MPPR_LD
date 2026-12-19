#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"

CONTRACT_RUN="${CONTRACT_RUN:-step19_contract_v1}"
RUN_NAME="${RUN_NAME:-step19_external_pretrain_seed20260728}"
EXTRA_ARGS=()
if [[ "${RESUME:-0}" == "1" ]]; then EXTRA_ARGS+=(--resume); fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then EXTRA_ARGS+=(--overwrite); fi
if [[ "${AMP:-1}" == "0" ]]; then EXTRA_ARGS+=(--no-amp); fi
if [[ -n "${MAX_TRAIN_CASES:-}" || -n "${MAX_VAL_CASES:-}" ]]; then
  EXTRA_ARGS+=(--diagnostic-subset)
  if [[ -n "${MAX_TRAIN_CASES:-}" ]]; then EXTRA_ARGS+=(--max-train-cases "$MAX_TRAIN_CASES"); fi
  if [[ -n "${MAX_VAL_CASES:-}" ]]; then EXTRA_ARGS+=(--max-val-cases "$MAX_VAL_CASES"); fi
fi

python code/ultra/19_external_anatomy_pretraining/scripts/train_transfer.py \
  --phase external_pretrain \
  --initialization scratch \
  --run-name "$RUN_NAME" \
  --manifest "code/ultra/19_external_anatomy_pretraining/audit/$CONTRACT_RUN/canonical_manifest.csv" \
  --audit-contract "code/ultra/19_external_anatomy_pretraining/audit/$CONTRACT_RUN/dataset_contract.json" \
  --epochs "${EPOCHS:-100}" \
  --patience "${PATIENCE:-20}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-4}" \
  --base-channels "${BASE_CHANNELS:-24}" \
  --latent-channels "${LATENT_CHANNELS:-2}" \
  --learning-rate "${LEARNING_RATE:-0.0001}" \
  --num-workers "${NUM_WORKERS:-0}" \
  --seed "${SEED:-20260728}" \
  --device "${DEVICE:-cuda}" \
  "${EXTRA_ARGS[@]}"
