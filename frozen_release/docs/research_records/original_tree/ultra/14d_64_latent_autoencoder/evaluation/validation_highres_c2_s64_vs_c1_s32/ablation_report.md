# Autoencoder Paired Ablation Summary

- Control: `step14c_c1_s32`
- Candidate: `highres_c2_s64`
- Paired val cases: 10
- Overall gate: **PASS**

## Metric comparison

| metric | control mean | candidate mean | delta | 95% CI of delta | improvement |
|---|---:|---:|---:|---:|---:|
| gradient_energy_ratio_error | 0.265874 | 0.114534 | -0.151340 | [-0.164218, -0.137878] | 56.92% |
| gradient_mae | 0.026326 | 0.016543 | -0.009783 | [-0.010723, -0.008883] | 37.16% |
| high_frequency_mae | 0.020861 | 0.014751 | -0.006110 | [-0.006662, -0.005564] | 29.29% |
| lesion_boundary_mae | 0.118249 | 0.051315 | -0.066934 | [-0.085686, -0.050142] | 56.60% |
| lesion_contrast_ratio_error | 0.091890 | 0.038960 | -0.052930 | [-0.108870, -0.006316] | 57.60% |
| lesion_mae | 0.084533 | 0.034677 | -0.049856 | [-0.060113, -0.039925] | 58.98% |
| mae | 0.048448 | 0.026637 | -0.021811 | [-0.026477, -0.018394] | 45.02% |
| nonlesion_foreground_mae | 0.042440 | 0.024655 | -0.017785 | [-0.020567, -0.015327] | 41.91% |
| rmse | 0.107227 | 0.053372 | -0.053855 | [-0.059901, -0.048824] | 50.22% |
| ssim3d_local | 0.874982 | 0.965136 | 0.090154 | [0.078674, 0.106818] | 10.30% |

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
