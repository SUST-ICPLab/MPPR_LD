#!/usr/bin/env bash
set -euo pipefail
: "${ASSET_ROOT:?Set original asset root}"
: "${TRIAL_DIR:?Set new private trial directory}"
: "${PREVIOUS_TRIAL:?Set repair04 directory}"
: "${CONTROL_TRIAL:?Set repair03 directory}"
: "${PYTHON_BIN:?Set infants Python}"
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/repair_geometry_trial.py"
"$PYTHON_BIN" -B -u "$SCRIPT" prepare --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --previous-trial "$PREVIOUS_TRIAL" --control-trial "$CONTROL_TRIAL"
"$PYTHON_BIN" -B -u "$SCRIPT" train --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --arm B3_boundary --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPT" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPT" select --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --seed 20260920
