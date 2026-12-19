#!/usr/bin/env bash
set -euo pipefail
PYTHON_EXE="${PYTHON_EXE:-python3}"
CONTROL_CSV="${CONTROL_CSV:?CONTROL_CSV is required}"
CANDIDATE_CSV="${CANDIDATE_CSV:?CANDIDATE_CSV is required}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR is required}"
cd "$(dirname "$0")/../../.."
exec "$PYTHON_EXE" code/ultra/14c_high_resolution_autoencoder/scripts/summarize_14c_ablation.py \
  --control-csv "$CONTROL_CSV" --candidate-csv "$CANDIDATE_CSV" --output-dir "$OUTPUT_DIR" \
  --control-label "${CONTROL_LABEL:-control}" --candidate-label "${CANDIDATE_LABEL:-step14d_candidate}" \
  --split-label "${SPLIT_LABEL:-val}" --bootstrap-repeats "${BOOTSTRAP_REPEATS:-10000}" --seed "${SEED:-20260722}"
