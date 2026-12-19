#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
REAL_MANIFEST="${REAL_MANIFEST:?Set REAL_MANIFEST to locked external holdout manifest}"
SYNTHETIC_MANIFEST="${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}"
OUT_DIR="${OUT_DIR:-code/ultra/21_top_journal_validation/reader_study_20260804}"
python code/ultra/21_top_journal_validation/scripts/prepare_reader_study_v2.py \
  --real-manifest "$REAL_MANIFEST" --synthetic-manifest "$SYNTHETIC_MANIFEST" \
  --out-dir "$OUT_DIR" --root "$ROOT" --n-real "${N_REAL:-30}" --n-synthetic "${N_SYNTHETIC:-30}" \
  --repeat-fraction "${REPEAT_FRACTION:-0.20}" --seed "${SEED:-20260804}"
