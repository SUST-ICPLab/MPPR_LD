# Autoencoder Reconstruction Evaluation

- Checkpoint: `code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt`
- Split: fixed Step18 `val` (10 cases)
- Decode source: deterministic posterior mean (`mu`)
- Latent shape: `[2, 64, 64, 64]`

## Primary metrics

| metric | mean | SD |
|---|---:|---:|
| mae | 0.026637 | 0.004696 |
| rmse | 0.053372 | 0.009276 |
| ssim3d_local | 0.965136 | 0.007907 |
| gradient_mae | 0.016543 | 0.002514 |
| high_frequency_mae | 0.014751 | 0.002508 |
| recon_gradient_energy_ratio | 0.885466 | 0.027500 |
| gradient_energy_ratio_error | 0.114534 | 0.027500 |
| lesion_mae | 0.034677 | 0.014753 |
| lesion_boundary_mae | 0.051315 | 0.031635 |
| lesion_contrast_preservation_ratio | 0.979904 | 0.051178 |
| lesion_contrast_ratio_error | 0.038960 | 0.037166 |
| nonlesion_foreground_mae | 0.024655 | 0.004613 |

## Per-case metrics

| subject | MAE | SSIM | gradient ratio | boundary MAE | contrast ratio |
|---|---:|---:|---:|---:|---:|
| 014 | 0.0263 | 0.9660 | 0.9386 | 0.0292 | 0.9725 |
| 101 | 0.0228 | 0.9597 | 0.8837 | 0.0416 | 1.0913 |
| 109 | 0.0294 | 0.9505 | 0.8980 | 0.1273 | 0.8822 |
| 178 | 0.0364 | 0.9640 | 0.8632 | 0.0394 | 0.9664 |
| 234 | 0.0265 | 0.9711 | 0.8837 | 0.0603 | 0.9795 |
| 290 | 0.0194 | 0.9766 | 0.8946 | 0.0621 | 0.9864 |
| 336 | 0.0231 | 0.9757 | 0.9066 | 0.0676 | 0.9525 |
| 373 | 0.0252 | 0.9662 | 0.8897 | 0.0287 | 1.0030 |
| 440 | 0.0303 | 0.9606 | 0.8518 | 0.0441 | 0.9865 |
| 447 | 0.0271 | 0.9610 | 0.8448 | 0.0128 | 0.9787 |

## Interpretation

A gradient or contrast ratio is ideal near 1.0, not maximized without bound. Use the paired ablation summary to decide promotion; do not select a model from test metrics repeatedly.
