#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python code/ultra/21_top_journal_validation/scripts/bind_step16c_evaluation_scope.py \
  --synthetic-manifest "${SYNTHETIC_MANIFEST:-code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv}" \
  --step20-protocol "${STEP20_PROTOCOL:-code/ultra/20_generation_parameter_evaluation/protocol/STEP20_PARAMETER_STUDY.json}" \
  --step1-promotion "${STEP1_PROMOTION:-code/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE1_TWO_SEED_PROMOTION.json}" \
  --step2-promotion "${STEP2_PROMOTION:-code/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE2_TWO_SEED_PROMOTION.json}" \
  --formal-protocol "${FORMAL_PROTOCOL:-code/ultra/16d_formal_synthetic_export/protocol/FORMAL_SYNTHESIS_PROTOCOL.json}" \
  --out-dir "${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_step16c_scope}" --root "$ROOT"
