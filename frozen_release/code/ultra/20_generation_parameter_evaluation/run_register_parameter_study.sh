#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
SCREEN_SUBJECTS="${SCREEN_SUBJECTS:-8}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

exec "${PYTHON_BIN}" code/ultra/20_generation_parameter_evaluation/scripts/register_parameter_study.py \
  --screen-subjects "${SCREEN_SUBJECTS}" \
  --sample-batch-size "${SAMPLE_BATCH_SIZE}" \
  "$@"
