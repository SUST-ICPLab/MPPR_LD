#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

ROOT="code/ultra/19b_external_anatomy_generation"

python "$ROOT/scripts/promote_stage2_two_seeds.py" \
  --gate-a "$ROOT/evaluation/step19b_stage2_qres64_bc40_seed20260732_val_gate/STAGE2_VISUAL_GATE.json" \
  --gate-b "$ROOT/evaluation/step19b_stage2_qres64_bc40_seed20260733_val_gate/STAGE2_VISUAL_GATE.json" \
  --output "$ROOT/evaluation/STAGE2_TWO_SEED_PROMOTION.json"
