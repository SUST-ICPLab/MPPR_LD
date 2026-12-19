# Step16C Multiscale Dataset Independent Audit

- Numeric status: **NUMERIC_PASS_REQUIRES_VISUAL_REVIEW**
- Flags: `[]`
- Payload split: `56 train / 10 validation`; 16 test cases are physically excluded and locked
- Exact reconstruction max abs: `4.76837158e-07`
- Residual D(r) max abs: `3.50177288e-07`
- 64-condition recomputation max abs: `0`
- 16-condition recomputation max abs: `0`
- Train/validation support range: `0.182775 / 0.247767 / 0.335104` (min/median/max)
- Visual montage uses train subjects only: `309,214,348,444,456,173`

A numeric pass is not permission to train. The train-only anatomical-support montage must be reviewed and
recorded as acceptable first. Test images are never shown in this audit report.
