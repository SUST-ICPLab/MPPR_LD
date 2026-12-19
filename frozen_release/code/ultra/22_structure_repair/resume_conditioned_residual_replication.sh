#!/usr/bin/env bash
set -euo pipefail
: "${ASSET_ROOT:?}"; : "${TRIAL_DIR:?}"; : "${CONTROL_TRIAL:?}"
: "${PYTHON_BIN:?}"; : "${FAILED_EXIT:?}"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts"
COMMON=(--asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --control-trial "$CONTROL_TRIAL")
"$PYTHON_BIN" -B -u "$SCRIPTS/resume_conditioned_residual_replication.py" register "${COMMON[@]}" --failed-exit "$FAILED_EXIT"
"$PYTHON_BIN" -B -u "$SCRIPTS/resume_conditioned_residual_replication.py" map-control "${COMMON[@]}"
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_conditioned_residual_trial.py" train --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --seed 20260921
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_conditioned_residual_trial.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260921
"$PYTHON_BIN" -B -u "$SCRIPTS/replicate_conditioned_residual.py" select "${COMMON[@]}"
"$PYTHON_BIN" -B -u "$SCRIPTS/verify_conditioned_residual_trial.py" --trial "$TRIAL_DIR" --split tune --seed 20260921 --out "$TRIAL_DIR/VERIFICATION_SEED20260921.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/summarize_repair_trial.py" --trial "$TRIAL_DIR" --split tune --seed 20260921 --out "$TRIAL_DIR/TUNE_AGGREGATE_SEED20260921.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/check_conditioned_residual_safety.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260921 --out "$TRIAL_DIR/SUPPLEMENTAL_SAFETY_SEED20260921.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/replicate_conditioned_residual.py" finalize "${COMMON[@]}"
"$PYTHON_BIN" -B -u "$SCRIPTS/resume_conditioned_residual_replication.py" check "${COMMON[@]}"
