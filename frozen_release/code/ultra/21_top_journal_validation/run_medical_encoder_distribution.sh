#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
DEVICE="${DEVICE:-cuda}"
BOOTSTRAP="${BOOTSTRAP:-1000}"
python code/ultra/21_top_journal_validation/scripts/medical_encoder_distribution.py \
  --real-manifest "${REAL_MANIFEST:-code/ultra/21_top_journal_validation/evaluation/step21_internal_manifest/INTERNAL_TRAIN_VAL_MANIFEST.csv}" \
  --synthetic-manifest "${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}" \
  --checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/19b_external_anatomy_generation/integration/step19b_bonbid_autoencoder.pt}" \
  --out-dir "${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_medical_encoder_distribution}" \
  --device "$DEVICE" --bootstrap "$BOOTSTRAP" --seed "${SEED:-20260804}" --root "$ROOT"
