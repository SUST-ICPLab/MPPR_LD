# Autoencoder Reconstruction Evaluation

- Checkpoint: `code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt`
- Split: fixed Step18 `test` (16 cases)
- Decode source: deterministic posterior mean (`mu`)
- Latent shape: `[2, 64, 64, 64]`

## Primary metrics

| metric | mean | SD |
|---|---:|---:|
| mae | 0.024347 | 0.003651 |
| rmse | 0.053835 | 0.006461 |
| ssim3d_local | 0.966737 | 0.005249 |
| gradient_mae | 0.016386 | 0.001994 |
| high_frequency_mae | 0.014626 | 0.001939 |
| recon_gradient_energy_ratio | 0.882923 | 0.026085 |
| gradient_energy_ratio_error | 0.117077 | 0.026085 |
| lesion_mae | 0.040356 | 0.020047 |
| lesion_boundary_mae | 0.046936 | 0.020763 |
| lesion_contrast_preservation_ratio | 1.016689 | 0.176087 |
| lesion_contrast_ratio_error | 0.096249 | 0.146363 |
| nonlesion_foreground_mae | 0.022684 | 0.003744 |

## Per-case metrics

| subject | MAE | SSIM | gradient ratio | boundary MAE | contrast ratio |
|---|---:|---:|---:|---:|---:|
| 001 | 0.0246 | 0.9642 | 0.9093 | 0.0227 | 0.9778 |
| 002 | 0.0260 | 0.9665 | 0.9181 | 0.0410 | 0.9858 |
| 069 | 0.0282 | 0.9544 | 0.9085 | 0.0339 | 1.0252 |
| 077 | 0.0217 | 0.9654 | 0.9238 | 0.0447 | 1.1883 |
| 125 | 0.0208 | 0.9667 | 0.8504 | 0.0243 | 0.9407 |
| 272 | 0.0215 | 0.9721 | 0.8567 | 0.0742 | 0.8598 |
| 275 | 0.0220 | 0.9681 | 0.9089 | 0.0823 | 0.7697 |
| 302 | 0.0269 | 0.9693 | 0.8807 | 0.0278 | 0.9474 |
| 306 | 0.0302 | 0.9626 | 0.8525 | 0.0550 | 0.9329 |
| 310 | 0.0291 | 0.9708 | 0.8682 | 0.0603 | 0.9833 |
| 393 | 0.0178 | 0.9787 | 0.8897 | 0.0814 | 0.9863 |
| 415 | 0.0199 | 0.9647 | 0.8879 | 0.0303 | 1.0277 |
| 436 | 0.0285 | 0.9613 | 0.8550 | 0.0347 | 0.9798 |
| 449 | 0.0247 | 0.9685 | 0.8685 | 0.0570 | 1.5869 |
| 455 | 0.0222 | 0.9684 | 0.8986 | 0.0601 | 1.0521 |
| 457 | 0.0253 | 0.9663 | 0.8502 | 0.0211 | 1.0234 |

## Interpretation

A gradient or contrast ratio is ideal near 1.0, not maximized without bound. Use the paired ablation summary to decide promotion; do not select a model from test metrics repeatedly.
