#!/usr/bin/env bash
set -euo pipefail

PYTHON_EXE="${PYTHON_EXE:-python3}"
cd "$(dirname "$0")/../../.."
exec "$PYTHON_EXE" code/ultra/16b_64_latent_diffusion/scripts/audit_dataset.py \
  --dataset "${DATASET:-code/ultra/16b_64_latent_diffusion/conditioned_dataset/step16b_conditioned_latents.pt}" \
  --condition-audit "${CONDITION_AUDIT:-code/ultra/16b_64_latent_diffusion/conditioned_dataset/condition_audit.csv}" \
  --output-dir "${OUTPUT_DIR:-code/ultra/16b_64_latent_diffusion/audit/conditioned_dataset}"
