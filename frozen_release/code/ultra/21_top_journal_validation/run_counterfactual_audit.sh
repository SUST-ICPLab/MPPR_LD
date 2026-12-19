#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
MANIFEST="${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}"
OUT_DIR="${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step20_v1_counterfactual}"
python code/ultra/21_top_journal_validation/scripts/counterfactual_condition_audit.py \
  --manifest "$MANIFEST" --out-dir "$OUT_DIR" --root "$ROOT" \
  --bootstrap "${BOOTSTRAP:-10000}" --seed "${SEED:-20260804}"
