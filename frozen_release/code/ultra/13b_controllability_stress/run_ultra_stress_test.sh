#!/usr/bin/env bash
set -euo pipefail

CONDA_ENV="${CONDA_ENV:-}"
PYTHON_BIN="${PYTHON_BIN:-python}"
DIFFUSION_CHECKPOINT="${DIFFUSION_CHECKPOINT:-code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt}"
DIFFUSION_OUTPUT_DIR="${DIFFUSION_OUTPUT_DIR:-code/step_12_lesion_aware_latent_diffusion/outputs}"
CONDITIONED_LATENT_PATH="${CONDITIONED_LATENT_PATH:-code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt}"
VAE_CHECKPOINT="${VAE_CHECKPOINT:-code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt}"
MAX_CASES="${MAX_CASES:-12}"
NUM_REPEATS="${NUM_REPEATS:-4}"
SEED="${SEED:-20260624}"
DEVICE="${DEVICE:-cuda}"
DECODE_BATCH_SIZE="${DECODE_BATCH_SIZE:-4}"
SAMPLE_NAME="${SAMPLE_NAME:-ultra_step13b}"
RUN_STAMP="${RUN_STAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_NAME="${SAMPLE_NAME}_${RUN_STAMP}"
STEP_DIR="code/ultra/13b_controllability_stress"
SELECTION_DIR="${SELECTION_DIR:-${STEP_DIR}/selection/${RUN_NAME}}"
SAMPLE_DIR="${SAMPLE_DIR:-${STEP_DIR}/samples/${RUN_NAME}}"
EVAL_DIR="${EVAL_DIR:-${STEP_DIR}/evaluation/${RUN_NAME}}"
FIGURE_DIR="${FIGURE_DIR:-${STEP_DIR}/figures/${RUN_NAME}}"
MAX_FIGURE_GROUPS="${MAX_FIGURE_GROUPS:-8}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${CONDA_ENV}" ]]; then
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate "${CONDA_ENV}"
fi

"${PYTHON_BIN}" "${STEP_DIR}/scripts/select_stress_cases.py" \
  --max-cases "${MAX_CASES}" \
  --output-dir "${SELECTION_DIR}"

LESION_INDICES="$(tr -d '\r\n' < "${SELECTION_DIR}/selected_indices.txt")"
FOREGROUND_INDICES="$("${PYTHON_BIN}" - <<PY
items = "${LESION_INDICES}".split(",")
print(",".join(items[: min(2, len(items))]))
PY
)"

"${PYTHON_BIN}" code/step_13_counterfactual_sampling/sample_counterfactual_step12.py \
  --diffusion-checkpoint "${DIFFUSION_CHECKPOINT}" \
  --diffusion-output-dir "${DIFFUSION_OUTPUT_DIR}" \
  --conditioned-latent-path "${CONDITIONED_LATENT_PATH}" \
  --foreground-indices "${FOREGROUND_INDICES}" \
  --lesion-indices "${LESION_INDICES}" \
  --include-zero-lesion \
  --include-foreground-swap-control \
  --num-repeats "${NUM_REPEATS}" \
  --vae-checkpoint "${VAE_CHECKPOINT}" \
  --output-dir "${SAMPLE_DIR}" \
  --decode-batch-size "${DECODE_BATCH_SIZE}" \
  --seed "${SEED}" \
  --device "${DEVICE}"

"${PYTHON_BIN}" code/step_13_counterfactual_sampling/evaluate_counterfactual_pairs.py \
  --sample-dir "${SAMPLE_DIR}" \
  --output-dir "${EVAL_DIR}"

"${PYTHON_BIN}" code/step_13_counterfactual_sampling/visualize_counterfactual_pairs.py \
  --sample-dir "${SAMPLE_DIR}" \
  --output-dir "${FIGURE_DIR}" \
  --max-groups "${MAX_FIGURE_GROUPS}"

"${PYTHON_BIN}" "${STEP_DIR}/scripts/summarize_ultra_stress.py" \
  --metrics-csv "${EVAL_DIR}/counterfactual_pair_metrics.csv" \
  --selected-cases "${SELECTION_DIR}/selected_cases.csv" \
  --output-dir "${EVAL_DIR}"

echo "[done] Ultra selection dir: ${SELECTION_DIR}"
echo "[done] Ultra sample dir: ${SAMPLE_DIR}"
echo "[done] Ultra evaluation dir: ${EVAL_DIR}"
echo "[done] Ultra figure dir: ${FIGURE_DIR}"
