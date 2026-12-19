#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python code/ultra/21_top_journal_validation/scripts/two_variant_stability.py \
  --synthetic-manifest "${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}" \
  --learned-features "${LEARNED_FEATURES:-code/ultra/21_top_journal_validation/evaluation/step21_medical_encoder_distribution_safe/MEDICAL_ENCODER_FEATURES_PICKLE_FREE.npz}" \
  --morphology-case-metrics "${MORPHOLOGY_METRICS:-code/ultra/21_top_journal_validation/evaluation/step21_morphology_topology_step16c/MORPHOLOGY_CASE_METRICS.csv}" \
  --counterfactual-metrics "${COUNTERFACTUAL_METRICS:-code/ultra/21_top_journal_validation/evaluation/step20_v1_counterfactual/COUNTERFACTUAL_PAIR_METRICS.csv}" \
  --out-dir "${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_two_variant_stability_step16c}" \
  --bootstrap "${BOOTSTRAP:-10000}" --seed "${SEED:-20260804}" --root "$ROOT"
