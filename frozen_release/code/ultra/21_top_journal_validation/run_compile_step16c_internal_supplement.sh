#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python code/ultra/21_top_journal_validation/scripts/compile_step16c_internal_supplement.py \
  --evaluation-root "${EVALUATION_ROOT:-code/ultra/21_top_journal_validation/evaluation}" \
  --sampling-config "${SAMPLING_CONFIG:-code/ultra/20_generation_parameter_evaluation/outputs/step20_new_synthetic_v1/sampling_config.json}" \
  --out-dir "${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_step16c_internal_supplement_complete}"
