# Autoencoder Reconstruction Evaluation

- Checkpoint: `code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c1_capacity_matched/best.pt`
- Split: fixed Step18 `val` (10 cases)
- Decode source: deterministic posterior mean (`mu`)
- Latent shape: `[1, 32, 32, 32]`

## Primary metrics

| metric | mean | SD |
|---|---:|---:|
| mae | 0.048448 | 0.008879 |
| rmse | 0.107227 | 0.014201 |
| ssim3d_local | 0.874982 | 0.029817 |
| gradient_mae | 0.026326 | 0.002897 |
| high_frequency_mae | 0.020861 | 0.002621 |
| recon_gradient_energy_ratio | 0.734126 | 0.034749 |
| gradient_energy_ratio_error | 0.265874 | 0.034749 |
| lesion_mae | 0.084533 | 0.030141 |
| lesion_boundary_mae | 0.118249 | 0.061117 |
| lesion_contrast_preservation_ratio | 0.976752 | 0.145510 |
| lesion_contrast_ratio_error | 0.091890 | 0.111319 |
| nonlesion_foreground_mae | 0.042440 | 0.006179 |

## Per-case metrics

| subject | MAE | SSIM | gradient ratio | boundary MAE | contrast ratio |
|---|---:|---:|---:|---:|---:|
| 014 | 0.0522 | 0.8818 | 0.8212 | 0.0656 | 1.0653 |
| 101 | 0.0407 | 0.8828 | 0.7413 | 0.0955 | 1.0600 |
| 109 | 0.0685 | 0.7942 | 0.7241 | 0.2525 | 0.6224 |
| 178 | 0.0573 | 0.8858 | 0.7019 | 0.0907 | 0.8595 |
| 234 | 0.0486 | 0.8692 | 0.7102 | 0.1491 | 1.0872 |
| 290 | 0.0437 | 0.8876 | 0.7104 | 0.1498 | 0.9871 |
| 336 | 0.0408 | 0.8957 | 0.7566 | 0.1647 | 0.9722 |
| 373 | 0.0407 | 0.8956 | 0.7347 | 0.0692 | 0.9872 |
| 440 | 0.0470 | 0.8691 | 0.7138 | 0.0935 | 0.9958 |
| 447 | 0.0449 | 0.8881 | 0.7272 | 0.0519 | 1.1307 |

## Interpretation

A gradient or contrast ratio is ideal near 1.0, not maximized without bound. Use the paired ablation summary to decide promotion; do not select a model from test metrics repeatedly.
