# Step 14C Paired Ablation Summary

- Control: `lowres_control`
- Candidate: `highres_c1_capacity_matched`
- Paired test cases: 16
- Overall gate: **PASS**

## Metric comparison

| metric | control mean | candidate mean | delta | 95% CI of delta | improvement |
|---|---:|---:|---:|---:|---:|
| gradient_energy_ratio_error | 0.448933 | 0.266556 | -0.182377 | [-0.189705, -0.172628] | 40.62% |
| gradient_mae | 0.029037 | 0.025740 | -0.003297 | [-0.003685, -0.002932] | 11.35% |
| high_frequency_mae | 0.022062 | 0.020472 | -0.001589 | [-0.001831, -0.001361] | 7.20% |
| lesion_boundary_mae | 0.189555 | 0.116839 | -0.072717 | [-0.089500, -0.057884] | 38.36% |
| lesion_contrast_ratio_error | 0.450707 | 0.195980 | -0.254727 | [-0.521721, -0.063201] | 56.52% |
| lesion_mae | 0.165110 | 0.102873 | -0.062237 | [-0.082314, -0.044852] | 37.69% |
| mae | 0.063788 | 0.043742 | -0.020046 | [-0.025057, -0.015368] | 31.43% |
| nonlesion_foreground_mae | 0.058398 | 0.039145 | -0.019253 | [-0.024399, -0.014432] | 32.97% |
| rmse | 0.141761 | 0.104639 | -0.037122 | [-0.041081, -0.033815] | 26.19% |
| ssim3d_local | 0.804744 | 0.886723 | 0.081979 | [0.071046, 0.095553] | 10.19% |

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
