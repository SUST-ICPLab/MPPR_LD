#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
CHECKPOINT="${CHECKPOINT:-}"
RUN_NAME="${RUN_NAME:-}"
DEVICE="${DEVICE:-}"
MAX_CASES="${MAX_CASES:-0}"
SAVE_RECONSTRUCTIONS="${SAVE_RECONSTRUCTIONS:-0}"

cd "$(dirname "$0")/../../.."

if [[ -z "$CHECKPOINT" ]]; then
  latest_run_file="code/ultra/14b_high_quality_autoencoder/outputs/latest_run.txt"
  if [[ ! -f "$latest_run_file" ]]; then
    echo "CHECKPOINT was not provided and latest_run.txt does not exist." >&2
    exit 1
  fi
  latest_run="$(head -n 1 "$latest_run_file")"
  CHECKPOINT="$latest_run/checkpoints/best.pt"
fi

args=(
  code/ultra/14b_high_quality_autoencoder/scripts/evaluate_autoencoder.py
  --checkpoint "$CHECKPOINT"
  --max-cases "$MAX_CASES"
)

if [[ -n "$RUN_NAME" ]]; then
  args+=(--run-name "$RUN_NAME")
fi

if [[ -n "$DEVICE" ]]; then
  args+=(--device "$DEVICE")
fi

if [[ "$SAVE_RECONSTRUCTIONS" == "1" ]]; then
  args+=(--save-reconstructions)
fi

"$PYTHON_EXE" "${args[@]}"
