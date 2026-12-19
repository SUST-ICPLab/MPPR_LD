#!/usr/bin/env bash
set -euo pipefail
: "${ASSET_ROOT:?}"; : "${TRIAL_DIR:?}"; : "${PREVIOUS_TRIAL:?}"; : "${PYTHON_BIN:?}"; : "${DIAGNOSTIC_DIR:?}"; : "${FAILED_TRIAL:?}"; : "${ROUTING_SMOKE:?}"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts"
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_conditioned_residual_trial.py" prepare --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --previous-trial "$PREVIOUS_TRIAL" --diagnostic "$DIAGNOSTIC_DIR" --failed-trial "$FAILED_TRIAL" --routing-smoke "$ROUTING_SMOKE"
"$PYTHON_BIN" -B -u "$SCRIPTS/check_conditioned_residual_safety.py" register --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_conditioned_residual_trial.py" smoke --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --previous-trial "$PREVIOUS_TRIAL"
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_conditioned_residual_trial.py" train --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_conditioned_residual_trial.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_conditioned_residual_trial.py" select --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPTS/verify_conditioned_residual_trial.py" --trial "$TRIAL_DIR" --split tune --seed 20260920 --out "$TRIAL_DIR/VERIFICATION.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/summarize_repair_trial.py" --trial "$TRIAL_DIR" --split tune --seed 20260920 --out "$TRIAL_DIR/TUNE_AGGREGATE.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/check_conditioned_residual_safety.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260920 --out "$TRIAL_DIR/SUPPLEMENTAL_SAFETY.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/compare_transport_trials.py" --previous "$FAILED_TRIAL" --current "$TRIAL_DIR" --out "$TRIAL_DIR/PREVIOUS_TRIAL_COMPARISON.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/compare_transport_trials.py" --previous "$PREVIOUS_TRIAL" --current "$TRIAL_DIR" --out "$TRIAL_DIR/TRIAL13_COMPARISON.json"
