#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19e_decoded_edge_guided_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${TRAIN_RUN:?Set TRAIN_RUN}"
: "${SAMPLE_RUN:?Set SAMPLE_RUN}"
: "${ORACLE_EVAL_RUN:?Set ORACLE_EVAL_RUN}"

"$PYTHON_BIN" "$STEP_DIR/scripts/sample_edge_generated_validation.py" \
  --step19d-gate "$ROOT_DIR/code/ultra/19d_deterministic_paired_high_frequency_refiner/evaluation/step19d_oracle_bc24_fp32_seed20260738_val_gate/ORACLE_VISUAL_GATE.json" \
  --checkpoint "$STEP_DIR/outputs/$TRAIN_RUN/checkpoints/best.pt" \
  --run-contract "$STEP_DIR/outputs/$TRAIN_RUN/run_contract.json" \
  --training-summary "$STEP_DIR/outputs/$TRAIN_RUN/training_summary.json" \
  --edge-gate "$STEP_DIR/evaluation/$ORACLE_EVAL_RUN/EDGE_VISUAL_GATE.json" \
  --output-dir "$STEP_DIR/samples/$SAMPLE_RUN" \
  --batch-size "${BATCH_SIZE:-1}" \
  --device "${DEVICE:-cuda}"
