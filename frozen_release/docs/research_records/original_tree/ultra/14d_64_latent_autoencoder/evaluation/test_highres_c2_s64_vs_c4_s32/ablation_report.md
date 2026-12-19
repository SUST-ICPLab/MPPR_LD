# Autoencoder Paired Ablation Summary

- Control: `step14c_c4_s32`
- Candidate: `highres_c2_s64`
- Paired test cases: 16
- Overall gate: **PASS**

## Metric comparison

| metric | control mean | candidate mean | delta | 95% CI of delta | improvement |
|---|---:|---:|---:|---:|---:|
| gradient_energy_ratio_error | 0.267160 | 0.117077 | -0.150083 | [-0.161214, -0.138875] | 56.18% |
| gradient_mae | 0.024087 | 0.016386 | -0.007701 | [-0.008337, -0.007069] | 31.97% |
| high_frequency_mae | 0.019497 | 0.014626 | -0.004871 | [-0.005196, -0.004550] | 24.98% |
| lesion_boundary_mae | 0.096943 | 0.046936 | -0.050007 | [-0.058785, -0.041976] | 51.58% |
| lesion_contrast_ratio_error | 0.134303 | 0.096249 | -0.038054 | [-0.089769, 0.014723] | 28.33% |
| lesion_mae | 0.082521 | 0.040356 | -0.042166 | [-0.050719, -0.035098] | 51.10% |
| mae | 0.039926 | 0.024347 | -0.015580 | [-0.017163, -0.013955] | 39.02% |
| nonlesion_foreground_mae | 0.036047 | 0.022684 | -0.013363 | [-0.015127, -0.011631] | 37.07% |
| rmse | 0.092937 | 0.053835 | -0.039102 | [-0.041274, -0.036878] | 42.07% |
| ssim3d_local | 0.909073 | 0.966737 | 0.057664 | [0.053434, 0.062116] | 6.34% |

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
