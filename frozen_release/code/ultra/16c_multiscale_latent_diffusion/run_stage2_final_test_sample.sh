#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
ROOT="code/ultra/16c_multiscale_latent_diffusion"

DEVICE="${DEVICE:-cuda}"
SAMPLE_BATCH_SIZE="${SAMPLE_BATCH_SIZE:-1}"
DATA_ROOT="${DATA_ROOT:-data-new}"

python "$ROOT/scripts/sample_stage2_final_test.py" \
  --device "$DEVICE" \
  --sample-batch-size "$SAMPLE_BATCH_SIZE" \
  --data-root "$DATA_ROOT"

echo "[done] One-time final-test sampling complete. Never rerun this command."
