# Step 14C Reconstruction Evaluation

- Checkpoint: `code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c1_capacity_matched/best.pt`
- Split: fixed Step18 `test` (16 cases)
- Decode source: deterministic posterior mean (`mu`)
- Latent shape: `[1, 32, 32, 32]`

## Primary metrics

| metric | mean | SD |
|---|---:|---:|
| mae | 0.043742 | 0.005293 |
| rmse | 0.104639 | 0.008424 |
| ssim3d_local | 0.886723 | 0.015659 |
| gradient_mae | 0.025740 | 0.003084 |
| high_frequency_mae | 0.020472 | 0.002447 |
| recon_gradient_energy_ratio | 0.733444 | 0.022401 |
| gradient_energy_ratio_error | 0.266556 | 0.022401 |
| lesion_mae | 0.102873 | 0.054666 |
| lesion_boundary_mae | 0.116839 | 0.048127 |
| lesion_contrast_preservation_ratio | 0.871844 | 0.286042 |
| lesion_contrast_ratio_error | 0.195980 | 0.241599 |
| nonlesion_foreground_mae | 0.039145 | 0.004897 |

## Per-case metrics

| subject | MAE | SSIM | gradient ratio | boundary MAE | contrast ratio |
|---|---:|---:|---:|---:|---:|
| 001 | 0.0381 | 0.8943 | 0.7876 | 0.0598 | 0.9426 |
| 002 | 0.0441 | 0.8643 | 0.7441 | 0.1036 | 0.9194 |
| 069 | 0.0540 | 0.8560 | 0.7267 | 0.0943 | 1.0067 |
| 077 | 0.0392 | 0.8954 | 0.7669 | 0.1092 | 1.2148 |
| 125 | 0.0427 | 0.8830 | 0.7500 | 0.0834 | 1.0177 |
| 272 | 0.0440 | 0.9149 | 0.7214 | 0.1633 | 0.5320 |
| 275 | 0.0402 | 0.8863 | 0.7358 | 0.2147 | 0.3889 |
| 302 | 0.0455 | 0.8843 | 0.7159 | 0.0851 | 0.9981 |
| 306 | 0.0505 | 0.8734 | 0.7052 | 0.1291 | 1.0248 |
| 310 | 0.0504 | 0.8953 | 0.7193 | 0.1605 | 1.0910 |
| 393 | 0.0352 | 0.9139 | 0.7362 | 0.2145 | 0.6432 |
| 415 | 0.0402 | 0.8866 | 0.7533 | 0.0878 | 1.0822 |
| 436 | 0.0459 | 0.8761 | 0.7048 | 0.0776 | 0.9432 |
| 449 | 0.0460 | 0.8888 | 0.7215 | 0.1071 | 0.1860 |
| 455 | 0.0367 | 0.8967 | 0.7252 | 0.1155 | 0.8535 |
| 457 | 0.0472 | 0.8781 | 0.7213 | 0.0639 | 1.1054 |

## Interpretation

A gradient or contrast ratio is ideal near 1.0, not maximized without bound. Use the paired ablation summary to decide promotion; do not select a model from test metrics repeatedly.
