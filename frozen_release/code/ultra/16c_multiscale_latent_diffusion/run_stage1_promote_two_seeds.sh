#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED_A="${SEED_A:-20260724}"
SEED_B="${SEED_B:-20260725}"
RUN_A="${RUN_A:-step16c_stage1_low16_seed${SEED_A}}"
RUN_B="${RUN_B:-step16c_stage1_low16_seed${SEED_B}}"
GATE_A="${GATE_A:-code/ultra/16c_multiscale_latent_diffusion/evaluation/${RUN_A}_val_gate/STAGE1_VISUAL_GATE.json}"
GATE_B="${GATE_B:-code/ultra/16c_multiscale_latent_diffusion/evaluation/${RUN_B}_val_gate/STAGE1_VISUAL_GATE.json}"

python code/ultra/16c_multiscale_latent_diffusion/scripts/promote_stage1_low16.py \
  --gate-a "$GATE_A" \
  --gate-b "$GATE_B" \
  --output code/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE1_TWO_SEED_PROMOTION.json
