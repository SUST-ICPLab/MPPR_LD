# Autoencoder Paired Ablation Summary

- Control: `step14c_c4_s32`
- Candidate: `highres_c1_s64`
- Paired val cases: 10
- Overall gate: **FAIL**

## Metric comparison

| metric | control mean | candidate mean | delta | 95% CI of delta | improvement |
|---|---:|---:|---:|---:|---:|
| gradient_energy_ratio_error | 0.272109 | 0.110937 | -0.161172 | [-0.182858, -0.139624] | 59.23% |
| gradient_mae | 0.024554 | 0.016561 | -0.007993 | [-0.009147, -0.006931] | 32.55% |
| high_frequency_mae | 0.019822 | 0.014807 | -0.005015 | [-0.005742, -0.004337] | 25.30% |
| lesion_boundary_mae | 0.100811 | 0.052235 | -0.048576 | [-0.064530, -0.033435] | 48.19% |
| lesion_contrast_ratio_error | 0.072012 | 0.073711 | 0.001700 | [-0.053023, 0.047091] | -2.36% |
| lesion_mae | 0.072060 | 0.036533 | -0.035527 | [-0.045394, -0.026188] | 49.30% |
| mae | 0.042331 | 0.026378 | -0.015953 | [-0.019756, -0.012430] | 37.69% |
| nonlesion_foreground_mae | 0.037032 | 0.024497 | -0.012535 | [-0.015037, -0.009886] | 33.85% |
| rmse | 0.094196 | 0.053750 | -0.040447 | [-0.045947, -0.035384] | 42.94% |
| ssim3d_local | 0.899486 | 0.963712 | 0.064226 | [0.054841, 0.077408] | 7.14% |

## Gate checks

- `global_mae_noninferior_5_percent`: PASS
- `gradient_energy_closer_to_one`: PASS
- `lesion_boundary_error_not_worse`: PASS
- `lesion_contrast_closer_to_one`: FAIL
- `at_least_one_edge_metric_strictly_better`: PASS
- `all_required_metrics_available`: PASS
- `overall_pass`: FAIL

## Decision rule

Promote only when global MAE is non-inferior within 5%, all three edge-preservation checks are non-worse, at least one is strictly better, and all required metrics are available. A failed gate means the new latent contract should not be used to retrain diffusion yet.
