#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$ROOT"
: "${EXTERNAL_MANIFEST:?Set locked EXTERNAL_HOLDOUT_LOCKED_MANIFEST path}"
: "${LATENT_PAYLOAD:?Set frozen Step19B multiscale payload path}"
: "${STAGE1_CHECKPOINT:?Set promoted Stage1 checkpoint path}"
: "${STAGE1_SHA256:?Set promoted Stage1 checkpoint SHA256}"
: "${STAGE2_CHECKPOINT:?Set promoted Stage2 checkpoint path}"
: "${STAGE2_SHA256:?Set promoted Stage2 checkpoint SHA256}"
: "${AUTOENCODER_CHECKPOINT:?Set frozen Step19B autoencoder checkpoint path}"
: "${AUTOENCODER_SHA256:?Set frozen autoencoder checkpoint SHA256}"
OUT_DIR="${OUT_DIR:-code/ultra/21_top_journal_validation/outputs/external_adc_step16c_fixed_20260804}"
python code/ultra/21_top_journal_validation/scripts/generate_external_holdout.py \
  --manifest "$EXTERNAL_MANIFEST" --latent-payload "$LATENT_PAYLOAD" \
  --stage1-checkpoint "$STAGE1_CHECKPOINT" --stage1-sha256 "$STAGE1_SHA256" \
  --stage2-checkpoint "$STAGE2_CHECKPOINT" --stage2-sha256 "$STAGE2_SHA256" \
  --autoencoder-checkpoint "$AUTOENCODER_CHECKPOINT" --autoencoder-sha256 "$AUTOENCODER_SHA256" \
  --output-dir "$OUT_DIR" --sample-seeds "${SAMPLE_SEEDS:-20260811,20260812,20260813,20260814,20260815}" \
  --sample-batch-size "${SAMPLE_BATCH_SIZE:-1}" --device "${DEVICE:-cuda}" --root "$ROOT"
