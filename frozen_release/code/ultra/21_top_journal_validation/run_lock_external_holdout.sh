#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
: "${EXTERNAL_MANIFEST:?Set EXTERNAL_MANIFEST to the new ADC/HIE CSV}"
OUT_DIR="${OUT_DIR:-code/ultra/21_top_journal_validation/locked_external_adc_20260804}"
DATASET_NAME="${DATASET_NAME:-NEW_EXTERNAL_ADC_COHORT_LOCKED}"
python code/ultra/21_top_journal_validation/scripts/lock_external_manifest.py \
  --manifest "$EXTERNAL_MANIFEST" \
  --forbidden-manifest code/ultra/19_external_anatomy_pretraining/audit/step19_contract_v1/canonical_manifest.csv \
  --out-dir "$OUT_DIR" \
  --dataset-name "$DATASET_NAME" \
  --site-column "${SITE_COLUMN:-site}" \
  --root "$ROOT"
