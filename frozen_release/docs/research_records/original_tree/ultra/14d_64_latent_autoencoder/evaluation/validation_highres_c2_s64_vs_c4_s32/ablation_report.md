# Autoencoder Paired Ablation Summary

- Control: `step14c_c4_s32`
- Candidate: `highres_c2_s64`
- Paired val cases: 10
- Overall gate: **PASS**

## Metric comparison

| metric | control mean | candidate mean | delta | 95% CI of delta | improvement |
|---|---:|---:|---:|---:|---:|
| gradient_energy_ratio_error | 0.272109 | 0.114534 | -0.157575 | [-0.176067, -0.138959] | 57.91% |
| gradient_mae | 0.024554 | 0.016543 | -0.008011 | [-0.008895, -0.007188] | 32.63% |
| high_frequency_mae | 0.019822 | 0.014751 | -0.005071 | [-0.005562, -0.004596] | 25.58% |
| lesion_boundary_mae | 0.100811 | 0.051315 | -0.049496 | [-0.064069, -0.035950] | 49.10% |
| lesion_contrast_ratio_error | 0.072012 | 0.038960 | -0.033052 | [-0.075357, 0.003225] | 45.90% |
| lesion_mae | 0.072060 | 0.034677 | -0.037383 | [-0.046893, -0.028369] | 51.88% |
| mae | 0.042331 | 0.026637 | -0.015694 | [-0.019029, -0.012510] | 37.07% |
| nonlesion_foreground_mae | 0.037032 | 0.024655 | -0.012377 | [-0.015419, -0.009447] | 33.42% |
| rmse | 0.094196 | 0.053372 | -0.040824 | [-0.045051, -0.036994] | 43.34% |
| ssim3d_local | 0.899486 | 0.965136 | 0.065651 | [0.056588, 0.077941] | 7.30% |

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
