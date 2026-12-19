#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

: "${FOLD:?Set FOLD to 0,1,2,3,or 4}"
if (( FOLD < 0 || FOLD > 4 )); then
  echo "FOLD must be within 0..4" >&2
  exit 2
fi

SEED="${SEED:-$((20260740 + FOLD))}"
RUN_NAME="${RUN_NAME:-step19b_stage1_crossfit_fold${FOLD}}"
TARGET_UPDATES="${TARGET_UPDATES:-3290}"
BATCH_SIZE="${BATCH_SIZE:-8}"
BASE_CHANNELS="${BASE_CHANNELS:-48}"
DEVICE="${DEVICE:-cuda}"
RESUME="${RESUME:-0}"

resume_args=()
if [[ "$RESUME" == "1" ]]; then
  resume_args+=(--resume)
fi

CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}" \
python code/ultra/19b_external_anatomy_generation/scripts/train_stage1_crossfit.py \
  --fold "$FOLD" \
  --run-name "$RUN_NAME" \
  --seed "$SEED" \
  --target-updates "$TARGET_UPDATES" \
  --batch-size "$BATCH_SIZE" \
  --base-channels "$BASE_CHANNELS" \
  --device "$DEVICE" \
  "${resume_args[@]}"
