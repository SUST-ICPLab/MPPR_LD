#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

SEED_A="${SEED_A:-20260730}"
SEED_B="${SEED_B:-20260731}"
RUN_A="${RUN_A:-step19b_stage1_low16_seed${SEED_A}}"
RUN_B="${RUN_B:-step19b_stage1_low16_seed${SEED_B}}"
GATE_A="${GATE_A:-code/ultra/19b_external_anatomy_generation/evaluation/${RUN_A}_val_gate/STAGE1_VISUAL_GATE.json}"
GATE_B="${GATE_B:-code/ultra/19b_external_anatomy_generation/evaluation/${RUN_B}_val_gate/STAGE1_VISUAL_GATE.json}"

python code/ultra/19b_external_anatomy_generation/scripts/promote_stage1_low16.py \
  --gate-a "$GATE_A" \
  --gate-b "$GATE_B" \
  --output code/ultra/19b_external_anatomy_generation/evaluation/STAGE1_TWO_SEED_PROMOTION.json
