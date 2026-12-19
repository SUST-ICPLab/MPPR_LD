#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
STEP_DIR="$ROOT_DIR/code/ultra/19e_decoded_edge_guided_refiner"
PYTHON_BIN="${PYTHON_BIN:-python}"
: "${RUN_NAME:?Set RUN_NAME}"
: "${SEED:?Set SEED}"
: "${INIT_CHECKPOINT:?Set INIT_CHECKPOINT}"

"$PYTHON_BIN" "$STEP_DIR/scripts/train_edge_refiner.py" \
  --run-name "$RUN_NAME" \
  --step19d-gate "$ROOT_DIR/code/ultra/19d_deterministic_paired_high_frequency_refiner/evaluation/step19d_oracle_bc24_fp32_seed20260738_val_gate/ORACLE_VISUAL_GATE.json" \
  --init-checkpoint "$INIT_CHECKPOINT" \
  --epochs "${EPOCHS:-2}" \
  --batch-size "${BATCH_SIZE:-1}" \
  --validation-batch-size "${VAL_BATCH_SIZE:-1}" \
  --gradient-accumulation-steps "${GRADIENT_ACCUMULATION_STEPS:-1}" \
  --base-channels "${BASE_CHANNELS:-24}" \
  --max-train-cases "${MAX_TRAIN_CASES:-4}" \
  --max-val-cases "${MAX_VAL_CASES:-2}" \
  --limit-train-batches "${LIMIT_TRAIN_BATCHES:-2}" \
  --limit-val-batches "${LIMIT_VAL_BATCHES:-1}" \
  --patience-evaluations "${PATIENCE_EVALUATIONS:-2}" \
  --seed "$SEED" \
  --device "${DEVICE:-cuda}" \
  --no-amp
