#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
DEVICE="${DEVICE:-cuda}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-1}"
DISTANCE_BATCH_SIZE="${DISTANCE_BATCH_SIZE:-4}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

exec "${PYTHON_BIN}" code/ultra/20_generation_parameter_evaluation/scripts/run_parameter_study.py \
  --device "${DEVICE}" \
  --sample-batch-size "${SAMPLE_BATCH_SIZE}" \
  --distance-batch-size "${DISTANCE_BATCH_SIZE}" \
  "$@"
