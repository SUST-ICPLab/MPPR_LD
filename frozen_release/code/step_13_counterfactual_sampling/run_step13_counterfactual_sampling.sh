#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
DIFFUSION_CHECKPOINT="${DIFFUSION_CHECKPOINT:-}"
DIFFUSION_OUTPUT_DIR="${DIFFUSION_OUTPUT_DIR:-code/step_12_lesion_aware_latent_diffusion/outputs}"
CONDITIONED_LATENT_PATH="${CONDITIONED_LATENT_PATH:-code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt}"
VAE_CHECKPOINT="${VAE_CHECKPOINT:-code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt}"
FOREGROUND_INDICES="${FOREGROUND_INDICES:-0,3}"
LESION_INDICES="${LESION_INDICES:-0,3}"
NUM_REPEATS="${NUM_REPEATS:-4}"
INCLUDE_FOREGROUND_SWAP_CONTROL="${INCLUDE_FOREGROUND_SWAP_CONTROL:-1}"
SEED="${SEED:-20260624}"
DEVICE="${DEVICE:-cuda}"
DECODE_BATCH_SIZE="${DECODE_BATCH_SIZE:-4}"
SAMPLE_NAME="${SAMPLE_NAME:-step13_counterfactual}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
SAMPLE_DIR="${SAMPLE_DIR:-code/step_13_counterfactual_sampling/samples/${SAMPLE_NAME}_${RUN_STAMP}}"
EVAL_DIR="${EVAL_DIR:-code/step_13_counterfactual_sampling/evaluation/${SAMPLE_NAME}_${RUN_STAMP}}"
FIGURE_DIR="${FIGURE_DIR:-code/step_13_counterfactual_sampling/figures/${SAMPLE_NAME}_${RUN_STAMP}}"
MAX_FIGURE_GROUPS="${MAX_FIGURE_GROUPS:-4}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

CHECKPOINT_ARGS=()
if [[ -n "${DIFFUSION_CHECKPOINT}" ]]; then
  CHECKPOINT_ARGS+=(--diffusion-checkpoint "${DIFFUSION_CHECKPOINT}")
fi

CONTROL_ARGS=()
if [[ "${INCLUDE_FOREGROUND_SWAP_CONTROL}" == "1" || "${INCLUDE_FOREGROUND_SWAP_CONTROL}" == "true" ]]; then
  CONTROL_ARGS+=(--include-foreground-swap-control)
else
  CONTROL_ARGS+=(--no-foreground-swap-control)
fi

python code/step_13_counterfactual_sampling/sample_counterfactual_step12.py \
  "${CHECKPOINT_ARGS[@]}" \
  --diffusion-output-dir "${DIFFUSION_OUTPUT_DIR}" \
  --conditioned-latent-path "${CONDITIONED_LATENT_PATH}" \
  --foreground-indices "${FOREGROUND_INDICES}" \
  --lesion-indices "${LESION_INDICES}" \
  --include-zero-lesion \
  "${CONTROL_ARGS[@]}" \
  --num-repeats "${NUM_REPEATS}" \
  --vae-checkpoint "${VAE_CHECKPOINT}" \
  --output-dir "${SAMPLE_DIR}" \
  --decode-batch-size "${DECODE_BATCH_SIZE}" \
  --seed "${SEED}" \
  --device "${DEVICE}"

python code/step_13_counterfactual_sampling/evaluate_counterfactual_pairs.py \
  --sample-dir "${SAMPLE_DIR}" \
  --output-dir "${EVAL_DIR}"

python code/step_13_counterfactual_sampling/visualize_counterfactual_pairs.py \
  --sample-dir "${SAMPLE_DIR}" \
  --output-dir "${FIGURE_DIR}" \
  --max-groups "${MAX_FIGURE_GROUPS}"

echo "[done] Step 13 sample dir: ${SAMPLE_DIR}"
echo "[done] Step 13 evaluation dir: ${EVAL_DIR}"
echo "[done] Step 13 figure dir: ${FIGURE_DIR}"
