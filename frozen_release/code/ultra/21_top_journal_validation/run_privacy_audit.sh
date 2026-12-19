#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
REAL_MANIFEST="${REAL_MANIFEST:?Set REAL_MANIFEST to train + external_holdout manifest}"
SYNTHETIC_MANIFEST="${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}"
OUT_DIR="${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step20_v1_privacy}"
python code/ultra/21_top_journal_validation/scripts/privacy_nearest_neighbor.py \
  --synthetic-manifest "$SYNTHETIC_MANIFEST" --real-manifest "$REAL_MANIFEST" \
  --out-dir "$OUT_DIR" --root "$ROOT"
