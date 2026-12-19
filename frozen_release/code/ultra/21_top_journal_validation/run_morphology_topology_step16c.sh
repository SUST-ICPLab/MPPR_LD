#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
TMP_DIR="${TMP_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_morphology_topology_v2}"
FINAL_DIR="${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_morphology_topology_step16c}"
python code/ultra/21_top_journal_validation/scripts/morphology_topology_audit_v2.py \
  --real-manifest "${REAL_MANIFEST:-code/ultra/21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv}" \
  --synthetic-manifest "${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}" \
  --reference-case-audit "${REFERENCE_CASE_AUDIT:-code/ultra/16c_multiscale_latent_diffusion/dataset/case_contract_audit.csv}" \
  --out-dir "$TMP_DIR" --bootstrap "${BOOTSTRAP:-10000}" --seed "${SEED:-20260804}" --root "$ROOT"
python code/ultra/21_top_journal_validation/scripts/finalize_morphology_step16c_scope.py \
  --source-dir "$TMP_DIR" --out-dir "$FINAL_DIR"
