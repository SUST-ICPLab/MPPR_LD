#!/usr/bin/env bash
set -euo pipefail
: "${ASSET_ROOT:?Set original asset root}"
: "${TRIAL_DIR:?Set new private trial directory}"
: "${PARENT_TRIAL:?Set repair01 directory}"
: "${PYTHON_BIN:?Set infants Python}"
SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/repair_gated_trial.py"
"$PYTHON_BIN" -B -u "$SCRIPT" prepare --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --parent-trial "$PARENT_TRIAL"
for arm in B1_original B3_boundary; do
  "$PYTHON_BIN" -B -u "$SCRIPT" train --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --arm "$arm" --seed 20260920
done
"$PYTHON_BIN" -B -u "$SCRIPT" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260920
"$PYTHON_BIN" -B -u "$SCRIPT" select --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --seed 20260920
