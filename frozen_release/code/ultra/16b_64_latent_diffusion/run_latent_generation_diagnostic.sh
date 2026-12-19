#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."

if [[ -n "${SAMPLED_LATENTS:-}" ]]; then
  IFS=',' read -r -a sample_paths <<< "$SAMPLED_LATENTS"
else
  sample_paths=(
    code/ultra/16b_64_latent_diffusion/samples/step16b_val014_ddim50/sampled_latents.pt
    code/ultra/16b_64_latent_diffusion/samples/step16b_val014_ddim50_g1p0/sampled_latents.pt
    code/ultra/16b_64_latent_diffusion/samples/step16b_val014_ddim200_g1p0/sampled_latents.pt
  )
fi

args=(
  code/ultra/16b_64_latent_diffusion/scripts/diagnose_latent_generation.py
  --real-latents "${REAL_LATENTS:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt}"
  --sampled-latents "${sample_paths[@]}"
  --autoencoder-checkpoint "${AUTOENCODER_CHECKPOINT:-code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt}"
  --data-root "${DATA_ROOT:-data-new}"
  --output-dir "${OUTPUT_DIR:-code/ultra/16b_64_latent_diffusion/audit/latent_generation_step16b_v1}"
  --subject-id "${SUBJECT_ID:-014}"
  --perturbation-scales 0 0.01 0.02 0.05 0.1 0.2
  --seed "${SEED:-20260723}"
  --perturbation-seed "${PERTURBATION_SEED:-20260724}"
  --device "${DEVICE:-cuda}"
)
if [[ "${OVERWRITE:-0}" == "1" ]]; then args+=(--overwrite); fi
exec "$PYTHON_EXE" "${args[@]}"
