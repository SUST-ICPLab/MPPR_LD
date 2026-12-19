#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
ARM="${ARM:-highres_c1_s64}"
DEVICE="${DEVICE:-cuda}"
RESUME="${RESUME:-1}"
FORCE="${FORCE:-0}"
AUDIT_SUMMARY="${AUDIT_SUMMARY:-code/ultra/14d_64_latent_autoencoder/audit/preprocessing_contract/preprocessing_audit_summary.json}"
cd "$(dirname "$0")/../../.."

if [[ ! -f "$AUDIT_SUMMARY" ]]; then
  echo "Missing preprocessing audit: $AUDIT_SUMMARY" >&2
  exit 1
fi
"$PYTHON_EXE" -c 'import json,sys; p=json.load(open(sys.argv[1])); sys.exit(0 if p["decision"]["isotropic_64_latent_allowed"] else 2)' "$AUDIT_SUMMARY"

case "$ARM" in
  highres_c1_s64) candidate_run=step14d_highres_c1_s64 ;;
  highres_c2_s64) candidate_run=step14d_highres_c2_s64 ;;
  *) echo "Unknown ARM=$ARM" >&2; exit 1 ;;
esac

candidate_checkpoint="code/ultra/14d_64_latent_autoencoder/outputs/$candidate_run/best.pt"
if [[ "$RESUME" == "1" && -f "$candidate_checkpoint" && "$FORCE" != "1" ]]; then
  echo "[skip] existing candidate checkpoint: $candidate_checkpoint"
else
  ARM="$ARM" DEVICE="$DEVICE" PYTHON_EXE="$PYTHON_EXE" OVERWRITE="$FORCE" \
    EPOCHS="${EPOCHS:-100}" PATIENCE="${PATIENCE:-20}" BATCH_SIZE="${BATCH_SIZE:-4}" \
    GRADIENT_ACCUMULATION_STEPS="${GRADIENT_ACCUMULATION_STEPS:-1}" BASE_CHANNELS="${BASE_CHANNELS:-24}" \
    SEED="${SEED:-20260722}" bash code/ultra/14d_64_latent_autoencoder/run_train_step14d.sh
fi

evaluate_if_needed() {
  local checkpoint="$1"
  local run_name="$2"
  local csv="code/ultra/14d_64_latent_autoencoder/evaluation/$run_name/reconstruction_metrics.csv"
  if [[ "$RESUME" == "1" && -f "$csv" && "$FORCE" != "1" ]]; then
    echo "[skip] existing validation evaluation: $csv"
  else
    CHECKPOINT="$checkpoint" RUN_NAME="$run_name" SPLIT=val DEVICE="$DEVICE" PYTHON_EXE="$PYTHON_EXE" OVERWRITE="$FORCE" \
      bash code/ultra/14d_64_latent_autoencoder/run_evaluate_step14d.sh
  fi
}

evaluate_if_needed \
  code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c1_capacity_matched/best.pt \
  baseline_step14c_c1_s32_val
evaluate_if_needed \
  code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c4_s32/best.pt \
  baseline_step14c_c4_s32_val
evaluate_if_needed "$candidate_checkpoint" "${candidate_run}_val"

candidate_csv="code/ultra/14d_64_latent_autoencoder/evaluation/${candidate_run}_val/reconstruction_metrics.csv"
status=0
if ! CONTROL_CSV=code/ultra/14d_64_latent_autoencoder/evaluation/baseline_step14c_c1_s32_val/reconstruction_metrics.csv \
  CANDIDATE_CSV="$candidate_csv" OUTPUT_DIR="code/ultra/14d_64_latent_autoencoder/evaluation/validation_${ARM}_vs_c1_s32" \
  CONTROL_LABEL=step14c_c1_s32 CANDIDATE_LABEL="$ARM" SPLIT_LABEL=val PYTHON_EXE="$PYTHON_EXE" \
  bash code/ultra/14d_64_latent_autoencoder/run_compare_step14d.sh; then status=2; fi
if ! CONTROL_CSV=code/ultra/14d_64_latent_autoencoder/evaluation/baseline_step14c_c4_s32_val/reconstruction_metrics.csv \
  CANDIDATE_CSV="$candidate_csv" OUTPUT_DIR="code/ultra/14d_64_latent_autoencoder/evaluation/validation_${ARM}_vs_c4_s32" \
  CONTROL_LABEL=step14c_c4_s32 CANDIDATE_LABEL="$ARM" SPLIT_LABEL=val PYTHON_EXE="$PYTHON_EXE" \
  bash code/ultra/14d_64_latent_autoencoder/run_compare_step14d.sh; then status=2; fi

if [[ "$status" != "0" ]]; then
  echo "[done] At least one validation comparison failed its gate. Inspect reports; do not run final test yet." >&2
  exit "$status"
fi
echo "[done] Step14D validation gates passed. The frozen candidate may proceed to final test."
