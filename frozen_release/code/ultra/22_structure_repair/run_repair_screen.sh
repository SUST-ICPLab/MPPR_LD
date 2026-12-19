#!/usr/bin/env bash
set -euo pipefail
: "${ASSET_ROOT:?Set original controlled asset root}"
: "${TRIAL_DIR:?Set prepared private trial directory}"
: "${PYTHON_BIN:?Set infants Python executable}"
REPAIR_SCRIPT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts/repair_decoder_trial.py"
test -f "$TRIAL_DIR/CACHE_COMPLETE.json"
for arm in B1_original B2_background B3_boundary; do
  "$PYTHON_BIN" -B -u "$REPAIR_SCRIPT" train --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --arm "$arm" --seed 20260920
done
"$PYTHON_BIN" -B -u "$REPAIR_SCRIPT" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260920
"$PYTHON_BIN" -B -u "$REPAIR_SCRIPT" select --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --seed 20260920
