#!/usr/bin/env bash
set -euo pipefail
: "${ASSET_ROOT:?Set original asset root}"
: "${TRIAL_DIR:?Set new private trial directory}"
: "${PREVIOUS_TRIAL:?Set repair07 directory}"
: "${DIAGNOSTIC_RESULT:?Set completed fit spatial moment diagnostic RESULT.json}"
: "${PYTHON_BIN:?Set infants Python}"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts"
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_moment_trial.py" prepare --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --previous-trial "$PREVIOUS_TRIAL" --diagnostic "$DIAGNOSTIC_RESULT"
"$PYTHON_BIN" -B -u "$SCRIPTS/check_conditional_safety.py" register --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_moment_trial.py" smoke --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_moment_trial.py" train --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_moment_trial.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPTS/repair_moment_trial.py" select --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPTS/verify_gated_trial.py" --trial "$TRIAL_DIR" --split tune --seed 20260920 --out "$TRIAL_DIR/VERIFICATION.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/summarize_repair_trial.py" --trial "$TRIAL_DIR" --split tune --seed 20260920 --out "$TRIAL_DIR/TUNE_AGGREGATE.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/check_conditional_safety.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260920 --out "$TRIAL_DIR/SUPPLEMENTAL_SAFETY.json"
