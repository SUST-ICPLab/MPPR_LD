# Step 14C Paired Ablation Summary

- Control: `lowres_control`
- Candidate: `highres_c4_s32`
- Paired test cases: 16
- Overall gate: **PASS**

## Metric comparison

| metric | control mean | candidate mean | delta | 95% CI of delta | improvement |
|---|---:|---:|---:|---:|---:|
| gradient_energy_ratio_error | 0.448933 | 0.267160 | -0.181773 | [-0.190138, -0.170567] | 40.49% |
| gradient_mae | 0.029037 | 0.024087 | -0.004950 | [-0.005421, -0.004482] | 17.05% |
| high_frequency_mae | 0.022062 | 0.019497 | -0.002564 | [-0.002881, -0.002250] | 11.62% |
| lesion_boundary_mae | 0.189555 | 0.096943 | -0.092612 | [-0.113197, -0.073915] | 48.86% |
| lesion_contrast_ratio_error | 0.450707 | 0.134303 | -0.316404 | [-0.620767, -0.117921] | 70.20% |
| lesion_mae | 0.165110 | 0.082521 | -0.082589 | [-0.110300, -0.059495] | 50.02% |
| mae | 0.063788 | 0.039926 | -0.023862 | [-0.028777, -0.019174] | 37.41% |
| nonlesion_foreground_mae | 0.058398 | 0.036047 | -0.022351 | [-0.027552, -0.017501] | 38.27% |
| rmse | 0.141761 | 0.092937 | -0.048823 | [-0.052506, -0.045720] | 34.44% |
| ssim3d_local | 0.804744 | 0.909073 | 0.104329 | [0.093143, 0.117890] | 12.96% |

## Gate checks

- `global_mae_noninferior_5_percent`: PASS
- `gradient_energy_closer_to_one`: PASS
- `lesion_boundary_error_not_worse`: PASS
- `lesion_contrast_closer_to_one`: PASS
- `at_least_one_edge_metric_strictly_better`: PASS
- `all_required_metrics_available`: PASS
- `overall_pass`: PASS

## Decision rule

Promote only when global MAE is non-inferior within 5%, all three edge-preservation checks are non-worse, at least one is strictly better, and all required metrics are available. A failed gate means the new latent contract should not be used to retrain diffusion yet.
