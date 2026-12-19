#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python code/ultra/21_top_journal_validation/scripts/morphology_topology_audit_v2.py \
  --real-manifest "${REAL_MANIFEST:-code/ultra/21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv}" \
  --synthetic-manifest "${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}" \
  --reference-case-audit "${REFERENCE_CASE_AUDIT:-code/ultra/19b_external_anatomy_generation/dataset/case_contract_audit.csv}" \
  --out-dir "${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_morphology_topology_v2}" \
  --bootstrap "${BOOTSTRAP:-10000}" --seed "${SEED:-20260804}" --root "$ROOT"
