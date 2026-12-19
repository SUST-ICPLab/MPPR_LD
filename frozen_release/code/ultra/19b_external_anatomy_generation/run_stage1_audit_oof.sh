#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

OOF_NAME="${OOF_NAME:-step19b_stage1_crossfit_v1}"
AUDIT_NAME="${AUDIT_NAME:-step19b_stage1_crossfit_oof_gate}"
DEVICE="${DEVICE:-cuda}"

python code/ultra/19b_external_anatomy_generation/scripts/audit_stage1_oof.py \
  --oof-payload "code/ultra/19b_external_anatomy_generation/oof/$OOF_NAME/stage1_train_oof_low.pt" \
  --output-dir "code/ultra/19b_external_anatomy_generation/evaluation/$AUDIT_NAME" \
  --device "$DEVICE"
