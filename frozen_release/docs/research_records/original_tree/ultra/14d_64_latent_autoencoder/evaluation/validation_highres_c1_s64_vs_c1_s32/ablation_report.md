# Autoencoder Paired Ablation Summary

- Control: `step14c_c1_s32`
- Candidate: `highres_c1_s64`
- Paired val cases: 10
- Overall gate: **PASS**

## Metric comparison

| metric | control mean | candidate mean | delta | 95% CI of delta | improvement |
|---|---:|---:|---:|---:|---:|
| gradient_energy_ratio_error | 0.265874 | 0.110937 | -0.154937 | [-0.171333, -0.138091] | 58.27% |
| gradient_mae | 0.026326 | 0.016561 | -0.009765 | [-0.010971, -0.008632] | 37.09% |
| high_frequency_mae | 0.020861 | 0.014807 | -0.006054 | [-0.006815, -0.005323] | 29.02% |
| lesion_boundary_mae | 0.118249 | 0.052235 | -0.066014 | [-0.086051, -0.047943] | 55.83% |
| lesion_contrast_ratio_error | 0.091890 | 0.073711 | -0.018178 | [-0.065407, 0.027072] | 19.78% |
| lesion_mae | 0.084533 | 0.036533 | -0.048001 | [-0.059011, -0.037735] | 56.78% |
| mae | 0.048448 | 0.026378 | -0.022070 | [-0.027700, -0.017627] | 45.55% |
| nonlesion_foreground_mae | 0.042440 | 0.024497 | -0.017944 | [-0.021425, -0.014705] | 42.28% |
| rmse | 0.107227 | 0.053750 | -0.053477 | [-0.060675, -0.047128] | 49.87% |
| ssim3d_local | 0.874982 | 0.963712 | 0.088730 | [0.076973, 0.106156] | 10.14% |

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
