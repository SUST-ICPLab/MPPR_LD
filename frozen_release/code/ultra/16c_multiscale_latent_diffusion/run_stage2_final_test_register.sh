#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
ROOT="code/ultra/16c_multiscale_latent_diffusion"

python "$ROOT/scripts/register_stage2_final_test_protocol.py"

echo "[done] Final-test protocol registered. Do not edit any Step16C final-test code from this point onward."
