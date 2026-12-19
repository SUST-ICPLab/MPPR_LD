#!/usr/bin/env bash
set -euo pipefail
PYTHON_EXE="${PYTHON_EXE:-python3}"
CHECKPOINT="${CHECKPOINT:?CHECKPOINT is required}"
GATE_SUMMARY="${GATE_SUMMARY:?GATE_SUMMARY is required}"
OUTPUT_DIR="${OUTPUT_DIR:?OUTPUT_DIR is required}"
SPLIT_MANIFEST="${SPLIT_MANIFEST:-code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv}"
cd "$(dirname "$0")/../../.."
args=(code/ultra/14c_high_resolution_autoencoder/scripts/export_highres_latents.py --checkpoint "$CHECKPOINT" --gate-summary "$GATE_SUMMARY" --split-manifest "$SPLIT_MANIFEST" --output-dir "$OUTPUT_DIR" --splits "${SPLITS:-train,val,test}" --device "${DEVICE:-cuda}" --batch-size "${BATCH_SIZE:-1}" --num-workers "${NUM_WORKERS:-0}")
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
if [[ "${ALLOW_FAILED_GATE:-0}" == "1" ]]; then args+=(--allow-failed-gate); fi
exec "$PYTHON_EXE" "${args[@]}"
