#!/usr/bin/env bash
set -euo pipefail
: "${ASSET_ROOT:?}"; : "${TRIAL_DIR:?}"; : "${PREVIOUS_TRIAL:?}"; : "${PYTHON_BIN:?}"
: "${FIRST_INDEPENDENT_RECORD:?}"; : "${FIRST_EXIT_RECORD:?}"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts"
"$PYTHON_BIN" -B -u "$SCRIPTS/replicate_bounded_diversity.py" register --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --previous-trial "$PREVIOUS_TRIAL" --first-audit "$FIRST_INDEPENDENT_RECORD" --first-exit "$FIRST_EXIT_RECORD"
"$PYTHON_BIN" -B -u "$SCRIPTS/replicate_bounded_diversity.py" train --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
"$PYTHON_BIN" -B -u "$SCRIPTS/replicate_bounded_diversity.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
"$PYTHON_BIN" -B -u "$SCRIPTS/replicate_bounded_diversity.py" score --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
"$PYTHON_BIN" -B -u "$SCRIPTS/verify_bounded_diversity_trial.py" --trial "$TRIAL_DIR" --split tune --seed 20260921 --out "$TRIAL_DIR/VERIFICATION_SEED20260921.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/summarize_repair_trial.py" --trial "$TRIAL_DIR" --split tune --seed 20260921 --out "$TRIAL_DIR/TUNE_AGGREGATE_SEED20260921.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/check_conditioned_residual_safety.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split tune --seed 20260921 --out "$TRIAL_DIR/SUPPLEMENTAL_SAFETY_SEED20260921.json"
"$PYTHON_BIN" -B -u "$SCRIPTS/replicate_bounded_diversity.py" finish --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
