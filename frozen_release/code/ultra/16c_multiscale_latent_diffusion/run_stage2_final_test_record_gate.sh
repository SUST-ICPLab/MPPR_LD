#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."
ROOT="code/ultra/16c_multiscale_latent_diffusion"

DECISION="${DECISION:?Set DECISION=PASS or DECISION=FAIL}"
REVIEWER="${REVIEWER:?Set REVIEWER to the human reviewer's identity}"
NOTE="${NOTE:?Set NOTE to a substantive visual review of at least 80 characters}"

python "$ROOT/scripts/record_stage2_final_test_gate.py" \
  --decision "$DECISION" \
  --reviewer "$REVIEWER" \
  --note "$NOTE"

echo "[done] Immutable final-test conclusion recorded."
