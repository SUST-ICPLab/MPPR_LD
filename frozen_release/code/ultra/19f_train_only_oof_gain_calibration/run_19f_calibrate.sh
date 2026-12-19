#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19f_train_only_oof_gain_calibration"
STEP19E_DIR="$ROOT_DIR/code/ultra/19e_decoded_edge_guided_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${TRAIN_RUN:?Set TRAIN_RUN}"
: "${ORACLE_EVAL_RUN:?Set ORACLE_EVAL_RUN}"
: "${FULL_EVAL_RUN:?Set FULL_EVAL_RUN}"
: "${RUN_NAME:?Set RUN_NAME}"

"$PYTHON_BIN" "$STEP_DIR/scripts/calibrate_oof_gain.py" \
  --step19d-gate "$ROOT_DIR/code/ultra/19d_deterministic_paired_high_frequency_refiner/evaluation/step19d_oracle_bc24_fp32_seed20260738_val_gate/ORACLE_VISUAL_GATE.json" \
  --checkpoint "$STEP19E_DIR/outputs/$TRAIN_RUN/checkpoints/best.pt" \
  --run-contract "$STEP19E_DIR/outputs/$TRAIN_RUN/run_contract.json" \
  --training-summary "$STEP19E_DIR/outputs/$TRAIN_RUN/training_summary.json" \
  --edge-gate "$STEP19E_DIR/evaluation/$ORACLE_EVAL_RUN/EDGE_VISUAL_GATE.json" \
  --full-chain-gate "$STEP19E_DIR/evaluation/$FULL_EVAL_RUN/GENERATED_FULL_CHAIN_GATE.json" \
  --output-dir "$STEP_DIR/calibration/$RUN_NAME" \
  --batch-size "${BATCH_SIZE:-1}" \
  --device "${DEVICE:-cuda}"
