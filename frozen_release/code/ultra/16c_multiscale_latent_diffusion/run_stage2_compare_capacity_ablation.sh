#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

BASE24_RUN="${BASE24_RUN:-step16c_stage2_qres64_seed20260726}"
BASE24_SAMPLE="${BASE24_SAMPLE:-step16c_stage2_qres64_bc24_seed20260726_val_ddim100_g1p0_ablation}"
BASE24_AUDIT="${BASE24_AUDIT:-step16c_stage2_qres64_bc24_seed20260726_val_gate_ablation}"
BASE40_RUN="${BASE40_RUN:-step16c_stage2_qres64_bc40_seed20260726}"
BASE40_SAMPLE="${BASE40_SAMPLE:-step16c_stage2_qres64_bc40_seed20260726_val_ddim100_g1p0}"
BASE40_AUDIT="${BASE40_AUDIT:-step16c_stage2_qres64_bc40_seed20260726_val_gate}"
OUTPUT_NAME="${OUTPUT_NAME:-step16c_stage2_capacity_bc24_vs_bc40_seed20260726}"

python code/ultra/16c_multiscale_latent_diffusion/scripts/compare_stage2_capacity_ablation.py \
  --base24-run "code/ultra/16c_multiscale_latent_diffusion/outputs/$BASE24_RUN" \
  --base24-samples "code/ultra/16c_multiscale_latent_diffusion/samples/$BASE24_SAMPLE" \
  --base24-audit "code/ultra/16c_multiscale_latent_diffusion/evaluation/$BASE24_AUDIT" \
  --base40-run "code/ultra/16c_multiscale_latent_diffusion/outputs/$BASE40_RUN" \
  --base40-samples "code/ultra/16c_multiscale_latent_diffusion/samples/$BASE40_SAMPLE" \
  --base40-audit "code/ultra/16c_multiscale_latent_diffusion/evaluation/$BASE40_AUDIT" \
  --output-dir "code/ultra/16c_multiscale_latent_diffusion/evaluation/$OUTPUT_NAME"
