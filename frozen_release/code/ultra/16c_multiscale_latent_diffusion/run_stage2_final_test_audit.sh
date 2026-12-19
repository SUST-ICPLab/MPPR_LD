#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
ROOT="code/ultra/16c_multiscale_latent_diffusion"
DEVICE="${DEVICE:-cuda}"

python "$ROOT/scripts/audit_stage2_final_test.py" --device "$DEVICE"

echo "[done] Inspect all three final-test montages before recording PASS or FAIL."
