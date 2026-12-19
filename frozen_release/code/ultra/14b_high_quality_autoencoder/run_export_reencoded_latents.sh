#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
CHECKPOINT="${CHECKPOINT:-}"
OUTPUT_DIR="${OUTPUT_DIR:-code/ultra/14b_high_quality_autoencoder/outputs/reencoded_latents}"
DEVICE="${DEVICE:-}"
BATCH_SIZE="${BATCH_SIZE:-1}"
LIMIT_CASES="${LIMIT_CASES:-0}"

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
  code/ultra/14b_high_quality_autoencoder/scripts/export_reencoded_latents.py
  --checkpoint "$CHECKPOINT"
  --output-dir "$OUTPUT_DIR"
  --batch-size "$BATCH_SIZE"
  --limit-cases "$LIMIT_CASES"
)

if [[ -n "$DEVICE" ]]; then
  args+=(--device "$DEVICE")
fi

"$PYTHON_EXE" "${args[@]}"
