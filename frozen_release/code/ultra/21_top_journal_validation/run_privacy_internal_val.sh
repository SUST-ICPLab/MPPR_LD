#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python code/ultra/21_top_journal_validation/scripts/privacy_internal_val.py \
  --real-manifest "${REAL_MANIFEST:-code/ultra/21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv}" \
  --synthetic-manifest "${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}" \
  --learned-features "${LEARNED_FEATURES:-code/ultra/21_top_journal_validation/evaluation/step21_medical_encoder_distribution/MEDICAL_ENCODER_FEATURES.npz}" \
  --out-dir "${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_privacy_internal_val}" \
  --subsample-repeats "${SUBSAMPLE_REPEATS:-2000}" --seed "${SEED:-20260804}" --root "$ROOT"
