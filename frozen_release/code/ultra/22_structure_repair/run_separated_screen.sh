#!/usr/bin/env bash
set -euo pipefail
: "${ASSET_ROOT:?Set original asset root}"
: "${TRIAL_DIR:?Set new private trial directory}"
: "${PREVIOUS_TRIAL:?Set repair06 directory}"
: "${PYTHON_BIN:?Set infants Python}"
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/repair_separated_trial.py"
"$PYTHON_BIN" -B -u "$SCRIPT" prepare --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --previous-trial "$PREVIOUS_TRIAL"
"$PYTHON_BIN" -B -u "$(dirname "$SCRIPT")/check_conditional_safety.py" register --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
"$PYTHON_BIN" -B -u "$SCRIPT" smoke --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
"$PYTHON_BIN" -B -u "$SCRIPT" train --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --arm B3_boundary --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPT" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPT" select --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --seed 20260920
