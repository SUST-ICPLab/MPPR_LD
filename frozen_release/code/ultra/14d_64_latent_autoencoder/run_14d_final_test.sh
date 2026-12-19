#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
ARM="${ARM:-highres_c1_s64}"
DEVICE="${DEVICE:-cuda}"
FORCE="${FORCE:-0}"
case "$ARM" in
  highres_c1_s64) candidate_run=step14d_highres_c1_s64 ;;
  highres_c2_s64) candidate_run=step14d_highres_c2_s64 ;;
  *) echo "Unknown ARM=$ARM" >&2; exit 1 ;;
esac
cd "$(dirname "$0")/../../.."

for baseline in c1_s32 c4_s32; do
  validation_gate="code/ultra/14d_64_latent_autoencoder/evaluation/validation_${ARM}_vs_${baseline}/ablation_summary.json"
  if [[ ! -f "$validation_gate" ]]; then echo "Missing validation gate: $validation_gate" >&2; exit 1; fi
  "$PYTHON_EXE" -c 'import json,sys; p=json.load(open(sys.argv[1])); sys.exit(0 if p["gate"]["overall_pass"] else 2)' "$validation_gate"
done

candidate_checkpoint="code/ultra/14d_64_latent_autoencoder/outputs/$candidate_run/best.pt"
candidate_eval="${candidate_run}_test"
candidate_csv="code/ultra/14d_64_latent_autoencoder/evaluation/$candidate_eval/reconstruction_metrics.csv"
if [[ -f "$candidate_csv" && "$FORCE" != "1" ]]; then
  echo "[skip] existing final test evaluation: $candidate_csv"
else
  CHECKPOINT="$candidate_checkpoint" RUN_NAME="$candidate_eval" SPLIT=test DEVICE="$DEVICE" PYTHON_EXE="$PYTHON_EXE" OVERWRITE="$FORCE" \
    bash code/ultra/14d_64_latent_autoencoder/run_evaluate_step14d.sh
fi

CONTROL_CSV=code/ultra/14c_high_resolution_autoencoder/evaluation/step14c_highres_c4_s32_test/reconstruction_metrics.csv \
CANDIDATE_CSV="$candidate_csv" OUTPUT_DIR="code/ultra/14d_64_latent_autoencoder/evaluation/test_${ARM}_vs_c4_s32" \
CONTROL_LABEL=step14c_c4_s32 CANDIDATE_LABEL="$ARM" SPLIT_LABEL=test PYTHON_EXE="$PYTHON_EXE" \
bash code/ultra/14d_64_latent_autoencoder/run_compare_step14d.sh
echo "[done] Step14D final test completed."
