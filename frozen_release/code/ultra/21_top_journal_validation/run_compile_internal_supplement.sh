#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python code/ultra/21_top_journal_validation/scripts/compile_internal_supplement.py \
  --evaluation-root "${EVALUATION_ROOT:-code/ultra/21_top_journal_validation/evaluation}" \
  --out-dir "${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_internal_supplement_complete}"
