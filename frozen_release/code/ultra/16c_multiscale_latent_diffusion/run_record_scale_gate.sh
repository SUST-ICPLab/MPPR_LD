#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
DECISION="${DECISION:?DECISION=PASS or FAIL is required after reviewing all three scale montages}"
REVIEWER="${REVIEWER:?REVIEWER is required}"
NOTE="${NOTE:?NOTE is required}"
cd "$(dirname "$0")/../../.."
args=(
  code/ultra/16c_multiscale_latent_diffusion/scripts/record_scale_gate.py
  --decision "$DECISION"
  --dataset "${DATASET:-code/ultra/16c_multiscale_latent_diffusion/dataset/step16c_multiscale_latents.pt}"
  --scale-audit-summary "${SCALE_AUDIT_SUMMARY:-code/ultra/16c_multiscale_latent_diffusion/audit/decomposition_scale/scale_audit_summary.json}"
  --scale-metrics "${SCALE_METRICS:-code/ultra/16c_multiscale_latent_diffusion/audit/decomposition_scale/scale_audit_metrics.csv}"
  --montage-sagittal "${MONTAGE_SAGITTAL:-code/ultra/16c_multiscale_latent_diffusion/audit/decomposition_scale/scale_audit_sagittal.png}"
  --montage-coronal "${MONTAGE_CORONAL:-code/ultra/16c_multiscale_latent_diffusion/audit/decomposition_scale/scale_audit_coronal.png}"
  --montage-axial "${MONTAGE_AXIAL:-code/ultra/16c_multiscale_latent_diffusion/audit/decomposition_scale/scale_audit_axial.png}"
  --support-visual-gate "${SUPPORT_VISUAL_GATE:-code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/SUPPORT_VISUAL_GATE.json}"
  --numeric-audit "${NUMERIC_AUDIT:-code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/audit_summary.json}"
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt}"
  --autoencoder-implementation "${AUTOENCODER_IMPLEMENTATION:-code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py}"
  --latent-path "${LATENT_PATH:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt}"
  --reviewer "$REVIEWER"
  --note "$NOTE"
  --output "${OUTPUT:-code/ultra/16c_multiscale_latent_diffusion/audit/decomposition_scale/SCALE_VISUAL_GATE.json}"
)
if [[ "$DECISION" == "PASS" ]]; then
  args+=(--selected-low-size "${SELECTED_LOW_SIZE:?SELECTED_LOW_SIZE=16 is required for PASS; low32 needs a new schema}")
elif [[ -n "${SELECTED_LOW_SIZE:-}" ]]; then
  echo "SELECTED_LOW_SIZE must be unset for DECISION=FAIL" >&2
  exit 2
fi
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
