#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../../.."

OOF_NAME="${OOF_NAME:-step19c_mid32_crossfit_v1}"
AUDIT_NAME="${AUDIT_NAME:-step19c_mid32_crossfit_oof_gate}"

python code/ultra/19c_three_scale_anatomy_generation/scripts/audit_mid32_oof.py \
  --oof-payload "code/ultra/19c_three_scale_anatomy_generation/oof/$OOF_NAME/mid32_train_oof_low32.pt" \
  --export-summary "code/ultra/19c_three_scale_anatomy_generation/oof/$OOF_NAME/oof_export_summary.json" \
  --output-dir "code/ultra/19c_three_scale_anatomy_generation/evaluation/$AUDIT_NAME" \
  --device "${DEVICE:-cuda}"
