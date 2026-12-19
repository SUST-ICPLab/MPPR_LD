#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

MANIFEST_RUN="${MANIFEST_RUN:-step18_step16c_final}" \
RUN_NAME="${RUN_NAME:-step18_primary_step16c_final}" \
EXPERIMENT_GROUPS="${EXPERIMENT_GROUPS:-real_only,traditional,copy_paste,step13,step16c}" \
SEEDS="${SEEDS:-20260718,20260719,20260720}" \
EPOCHS="${EPOCHS:-200}" \
PATIENCE="${PATIENCE:-30}" \
BATCH_SIZE="${BATCH_SIZE:-4}" \
BASE_CHANNELS="${BASE_CHANNELS:-8}" \
STEPS_PER_EPOCH="${STEPS_PER_EPOCH:-64}" \
DEVICE="${DEVICE:-cuda}" \
RESUME="${RESUME:-1}" \
bash code/ultra/18_downstream_validation/run_step18_experiments.sh
