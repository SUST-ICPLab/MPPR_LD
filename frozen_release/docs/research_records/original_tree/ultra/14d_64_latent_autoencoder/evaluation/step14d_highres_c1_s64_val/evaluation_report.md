# Autoencoder Reconstruction Evaluation

- Checkpoint: `code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c1_s64/best.pt`
- Split: fixed Step18 `val` (10 cases)
- Decode source: deterministic posterior mean (`mu`)
- Latent shape: `[1, 64, 64, 64]`

## Primary metrics

| metric | mean | SD |
|---|---:|---:|
| mae | 0.026378 | 0.006602 |
| rmse | 0.053750 | 0.010510 |
| ssim3d_local | 0.963712 | 0.008294 |
| gradient_mae | 0.016561 | 0.002821 |
| high_frequency_mae | 0.014807 | 0.002828 |
| recon_gradient_energy_ratio | 0.889063 | 0.028573 |
| gradient_energy_ratio_error | 0.110937 | 0.028573 |
| lesion_mae | 0.036533 | 0.015849 |
| lesion_boundary_mae | 0.052235 | 0.029203 |
| lesion_contrast_preservation_ratio | 0.982580 | 0.100540 |
| lesion_contrast_ratio_error | 0.073711 | 0.066396 |
| nonlesion_foreground_mae | 0.024497 | 0.006896 |

## Per-case metrics

| subject | MAE | SSIM | gradient ratio | boundary MAE | contrast ratio |
|---|---:|---:|---:|---:|---:|
| 014 | 0.0270 | 0.9655 | 0.9351 | 0.0298 | 1.0611 |
| 101 | 0.0256 | 0.9626 | 0.8774 | 0.0445 | 1.0881 |
| 109 | 0.0254 | 0.9539 | 0.9095 | 0.1227 | 0.7635 |
| 178 | 0.0429 | 0.9669 | 0.8684 | 0.0377 | 0.9825 |
| 234 | 0.0216 | 0.9625 | 0.8950 | 0.0569 | 1.0796 |
| 290 | 0.0220 | 0.9769 | 0.9070 | 0.0642 | 0.8986 |
| 336 | 0.0187 | 0.9767 | 0.9123 | 0.0686 | 0.9097 |
| 373 | 0.0268 | 0.9626 | 0.8886 | 0.0300 | 1.0299 |
| 440 | 0.0298 | 0.9543 | 0.8547 | 0.0468 | 0.9900 |
| 447 | 0.0242 | 0.9552 | 0.8425 | 0.0210 | 1.0227 |

## Interpretation

A gradient or contrast ratio is ideal near 1.0, not maximized without bound. Use the paired ablation summary to decide promotion; do not select a model from test metrics repeatedly.
