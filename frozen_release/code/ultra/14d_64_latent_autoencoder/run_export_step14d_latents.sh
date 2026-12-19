#!/usr/bin/env bash
set -euo pipefail
PYTHON_EXE="${PYTHON_EXE:-python3}"
ARM="${ARM:-highres_c1_s64}"
case "$ARM" in
  highres_c1_s64) candidate_run=step14d_highres_c1_s64 ;;
  highres_c2_s64) candidate_run=step14d_highres_c2_s64 ;;
  *) echo "Unknown ARM=$ARM" >&2; exit 1 ;;
esac
cd "$(dirname "$0")/../../.."
exec "$PYTHON_EXE" code/ultra/14c_high_resolution_autoencoder/scripts/export_highres_latents.py \
  --checkpoint "code/ultra/14d_64_latent_autoencoder/outputs/$candidate_run/best.pt" \
  --gate-summary "code/ultra/14d_64_latent_autoencoder/evaluation/test_${ARM}_vs_c4_s32/ablation_summary.json" \
  --split-manifest code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv \
  --output-dir "${OUTPUT_DIR:-code/ultra/14d_64_latent_autoencoder/outputs/${candidate_run}_reencoded_latents}" \
  --splits "${SPLITS:-train,val,test}" --device "${DEVICE:-cuda}" --batch-size "${BATCH_SIZE:-1}" --num-workers "${NUM_WORKERS:-0}" "${@:1}"
