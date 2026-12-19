#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
python code/ultra/21_top_journal_validation/scripts/lock_internal_train_val_manifest.py \
  --metadata "${METADATA:-data-new/BONBID_HIE/metadata.csv}" \
  --split-manifest "${SPLIT_MANIFEST:-code/ultra/18_downstream_validation/datasets/step18_split_final/holdout/subject_split.csv}" \
  --out-dir "${OUT_DIR:-code/ultra/21_top_journal_validation/evaluation/step21_internal_manifest}" \
  --root "$ROOT"
