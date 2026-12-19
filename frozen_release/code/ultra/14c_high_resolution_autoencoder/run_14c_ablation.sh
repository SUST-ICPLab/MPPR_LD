#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
ARMS="${ARMS:-lowres_control,highres_c4_s32}"
DEVICE="${DEVICE:-cuda}"
EPOCHS="${EPOCHS:-100}"
PATIENCE="${PATIENCE:-20}"
BATCH_SIZE="${BATCH_SIZE:-1}"
BASE_CHANNELS="${BASE_CHANNELS:-24}"
SEED="${SEED:-20260721}"
RESUME="${RESUME:-1}"
FORCE="${FORCE:-0}"
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
cd "$ROOT"

IFS=',' read -r -a arm_list <<< "$ARMS"
status=0
for arm in "${arm_list[@]}"; do
  case "$arm" in
    lowres_control) run_name="step14c_lowres_control"; downsample=8; latent_channels=8 ;;
    highres_c1_capacity_matched) run_name="step14c_highres_c1_capacity_matched"; downsample=4; latent_channels=1 ;;
    highres_c4_s32) run_name="step14c_highres_c4_s32"; downsample=4; latent_channels=4 ;;
    *) echo "Unknown arm: $arm" >&2; exit 1 ;;
  esac
  checkpoint="code/ultra/14c_high_resolution_autoencoder/outputs/$run_name/best.pt"
  if [[ "$RESUME" == "1" && -f "$checkpoint" && "$FORCE" != "1" ]]; then
    echo "[skip] existing checkpoint: $checkpoint"
  else
    RUN_NAME="$run_name" SPATIAL_DOWNSAMPLE="$downsample" LATENT_CHANNELS="$latent_channels" BASE_CHANNELS="$BASE_CHANNELS" EPOCHS="$EPOCHS" PATIENCE="$PATIENCE" BATCH_SIZE="$BATCH_SIZE" SEED="$SEED" DEVICE="$DEVICE" PYTHON_EXE="$PYTHON_EXE" OVERWRITE="$FORCE" bash code/ultra/14c_high_resolution_autoencoder/run_train_highres_autoencoder.sh
  fi
  eval_name="${run_name}_test"
  eval_csv="code/ultra/14c_high_resolution_autoencoder/evaluation/$eval_name/reconstruction_metrics.csv"
  if [[ "$RESUME" == "1" && -f "$eval_csv" && "$FORCE" != "1" ]]; then
    echo "[skip] existing evaluation: $eval_csv"
  else
    CHECKPOINT="$checkpoint" RUN_NAME="$eval_name" DEVICE="$DEVICE" PYTHON_EXE="$PYTHON_EXE" OVERWRITE="$FORCE" bash code/ultra/14c_high_resolution_autoencoder/run_evaluate_highres_autoencoder.sh
  fi
done

control_csv="code/ultra/14c_high_resolution_autoencoder/evaluation/step14c_lowres_control_test/reconstruction_metrics.csv"
if [[ "$ARMS" == *"highres_c1_capacity_matched"* ]]; then
  candidate_csv="code/ultra/14c_high_resolution_autoencoder/evaluation/step14c_highres_c1_capacity_matched_test/reconstruction_metrics.csv"
  if ! CONTROL_CSV="$control_csv" CANDIDATE_CSV="$candidate_csv" OUTPUT_DIR="code/ultra/14c_high_resolution_autoencoder/evaluation/ablation_c1_vs_control" PYTHON_EXE="$PYTHON_EXE" CONTROL_LABEL=lowres_control CANDIDATE_LABEL=highres_c1_capacity_matched bash code/ultra/14c_high_resolution_autoencoder/run_summarize_14c_ablation.sh; then status=2; fi
fi
if [[ "$ARMS" == *"highres_c4_s32"* ]]; then
  candidate_csv="code/ultra/14c_high_resolution_autoencoder/evaluation/step14c_highres_c4_s32_test/reconstruction_metrics.csv"
  if ! CONTROL_CSV="$control_csv" CANDIDATE_CSV="$candidate_csv" OUTPUT_DIR="code/ultra/14c_high_resolution_autoencoder/evaluation/ablation_c4_vs_control" PYTHON_EXE="$PYTHON_EXE" CONTROL_LABEL=lowres_control CANDIDATE_LABEL=highres_c4_s32 bash code/ultra/14c_high_resolution_autoencoder/run_summarize_14c_ablation.sh; then status=2; fi
fi
if [[ "$status" != "0" ]]; then echo "[done] At least one ablation gate FAILED; do not export latents." >&2; exit "$status"; fi
echo "[done] Step14C ablation completed. Inspect evaluation/ablation_* before export."
