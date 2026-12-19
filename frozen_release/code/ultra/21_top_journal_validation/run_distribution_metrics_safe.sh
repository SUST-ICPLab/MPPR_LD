#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
REAL_MANIFEST="${REAL_MANIFEST:?Set REAL_MANIFEST to the frozen train-only manifest}"
SYNTHETIC_MANIFEST="${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}"
OUT_DIR="${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step20_v1_distribution_metrics}"
mkdir -p "$OUT_DIR"
python code/ultra/21_top_journal_validation/scripts/distribution_metrics.py \
  --real-manifest "$REAL_MANIFEST" \
  --synthetic-manifest "$SYNTHETIC_MANIFEST" \
  --out-dir "$OUT_DIR" \
  --root "$ROOT" \
  --feature-size 8
