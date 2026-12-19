#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

ROOT="code/ultra/16c_multiscale_latent_diffusion"

python "$ROOT/scripts/promote_stage2_two_seeds.py" \
  --gate-a "$ROOT/evaluation/step16c_stage2_qres64_bc40_seed20260726_val_gate/STAGE2_VISUAL_GATE.json" \
  --gate-b "$ROOT/evaluation/step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json" \
  --output "$ROOT/evaluation/STAGE2_TWO_SEED_PROMOTION.json"
