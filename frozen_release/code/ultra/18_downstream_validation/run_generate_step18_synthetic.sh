#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
MANIFEST_RUN="${MANIFEST_RUN:-step18_split_20260718}"
SPLIT_NAME="${SPLIT_NAME:-holdout}"
OUTPUT_NAME="${OUTPUT_NAME:-step18_train_conditions_20260718}"
DIFFUSION_CHECKPOINT="${DIFFUSION_CHECKPOINT:-code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt}"
VAE_CHECKPOINT="${VAE_CHECKPOINT:-code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt}"
SAMPLES_PER_SUBJECT="${SAMPLES_PER_SUBJECT:-1}"
BATCH_SIZE="${BATCH_SIZE:-2}"
SEED="${SEED:-20260718}"
DEVICE="${DEVICE:-cuda}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

SUBJECT_SPLIT="code/ultra/18_downstream_validation/datasets/${MANIFEST_RUN}/${SPLIT_NAME}/subject_split.csv"
OUTPUT_DIR="code/ultra/18_downstream_validation/datasets/generated/${OUTPUT_NAME}"
"${PYTHON_BIN}" code/ultra/18_downstream_validation/scripts/generate_step18_synthetic.py \
  --subject-split "${SUBJECT_SPLIT}" \
  --diffusion-checkpoint "${DIFFUSION_CHECKPOINT}" \
  --vae-checkpoint "${VAE_CHECKPOINT}" \
  --output-dir "${OUTPUT_DIR}" \
  --samples-per-subject "${SAMPLES_PER_SUBJECT}" \
  --batch-size "${BATCH_SIZE}" \
  --seed "${SEED}" \
  --device "${DEVICE}"

echo "[done] Step18 generated config: ${OUTPUT_DIR}/sampling_config.json"
