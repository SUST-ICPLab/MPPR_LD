#!/usr/bin/env bash
set -euo pipefail
: "${ASSET_ROOT:?}"; : "${TRIAL_DIR:?}"; : "${CONTROL_TRIAL:?}"
: "${PYTHON_BIN:?}"; : "${SECOND_INDEPENDENT:?}"; : "${SECOND_EXIT:?}"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/scripts"
COMMON=(--trial "$TRIAL_DIR" --control-trial "$CONTROL_TRIAL")
"$PYTHON_BIN" -B -u "$SCRIPTS/audit_conditioned_residual.py" register "${COMMON[@]}" --second-independent "$SECOND_INDEPENDENT" --second-exit "$SECOND_EXIT"
for SEED in 20260920 20260921; do
    "$PYTHON_BIN" -B -u "$SCRIPTS/audit_conditioned_residual.py" check "${COMMON[@]}"
    "$PYTHON_BIN" -B -u "$SCRIPTS/repair_conditioned_residual_trial.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split audit --seed "$SEED"
    "$PYTHON_BIN" -B -u "$SCRIPTS/verify_conditioned_residual_trial.py" --trial "$TRIAL_DIR" --split audit --seed "$SEED" --out "$TRIAL_DIR/AUDIT_VERIFICATION_SEED${SEED}.json"
    "$PYTHON_BIN" -B -u "$SCRIPTS/summarize_repair_trial.py" --trial "$TRIAL_DIR" --split audit --seed "$SEED" --out "$TRIAL_DIR/AUDIT_AGGREGATE_SEED${SEED}.json"
    "$PYTHON_BIN" -B -u "$SCRIPTS/check_conditioned_residual_safety.py" evaluate --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR" --split audit --seed "$SEED" --out "$TRIAL_DIR/AUDIT_SUPPLEMENTAL_SAFETY_SEED${SEED}.json"
    "$PYTHON_BIN" -B -u "$SCRIPTS/audit_conditioned_residual.py" score "${COMMON[@]}" --seed "$SEED"
done
"$PYTHON_BIN" -B -u "$SCRIPTS/audit_conditioned_residual.py" finalize "${COMMON[@]}"
