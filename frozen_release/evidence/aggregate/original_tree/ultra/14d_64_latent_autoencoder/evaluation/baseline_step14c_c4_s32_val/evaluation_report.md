# Autoencoder Reconstruction Evaluation

- Checkpoint: `code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c4_s32/best.pt`
- Split: fixed Step18 `val` (10 cases)
- Decode source: deterministic posterior mean (`mu`)
- Latent shape: `[4, 32, 32, 32]`

## Primary metrics

| metric | mean | SD |
|---|---:|---:|
| mae | 0.042331 | 0.007197 |
| rmse | 0.094196 | 0.011558 |
| ssim3d_local | 0.899486 | 0.023321 |
| gradient_mae | 0.024554 | 0.002751 |
| high_frequency_mae | 0.019822 | 0.002482 |
| recon_gradient_energy_ratio | 0.727891 | 0.039162 |
| gradient_energy_ratio_error | 0.272109 | 0.039162 |
| lesion_mae | 0.072060 | 0.027768 |
| lesion_boundary_mae | 0.100811 | 0.054778 |
| lesion_contrast_preservation_ratio | 0.950287 | 0.088521 |
| lesion_contrast_ratio_error | 0.072012 | 0.069427 |
| nonlesion_foreground_mae | 0.037032 | 0.006100 |

## Per-case metrics

| subject | MAE | SSIM | gradient ratio | boundary MAE | contrast ratio |
|---|---:|---:|---:|---:|---:|
| 014 | 0.0404 | 0.8970 | 0.8206 | 0.0587 | 0.9469 |
| 101 | 0.0413 | 0.9071 | 0.7193 | 0.0831 | 0.9680 |
| 109 | 0.0540 | 0.8375 | 0.7003 | 0.2193 | 0.8394 |
| 178 | 0.0549 | 0.9073 | 0.6916 | 0.0786 | 0.7783 |
| 234 | 0.0400 | 0.8955 | 0.6884 | 0.1306 | 0.9031 |
| 290 | 0.0429 | 0.9098 | 0.7040 | 0.1380 | 0.9839 |
| 336 | 0.0342 | 0.9202 | 0.7492 | 0.1324 | 0.9943 |
| 373 | 0.0326 | 0.9176 | 0.7472 | 0.0565 | 0.9777 |
| 440 | 0.0410 | 0.8967 | 0.7225 | 0.0783 | 1.0529 |
| 447 | 0.0421 | 0.9062 | 0.7359 | 0.0326 | 1.0586 |

## Interpretation

A gradient or contrast ratio is ideal near 1.0, not maximized without bound. Use the paired ablation summary to decide promotion; do not select a model from test metrics repeatedly.
