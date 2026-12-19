# Step 14C Reconstruction Evaluation

- Checkpoint: `code/ultra/14c_high_resolution_autoencoder/outputs/step14c_lowres_control/best.pt`
- Split: fixed Step18 `test` (16 cases)
- Decode source: deterministic posterior mean (`mu`)
- Latent shape: `[8, 16, 16, 16]`

## Primary metrics

| metric | mean | SD |
|---|---:|---:|
| mae | 0.063788 | 0.010297 |
| rmse | 0.141761 | 0.010836 |
| ssim3d_local | 0.804744 | 0.035591 |
| gradient_mae | 0.029037 | 0.003641 |
| high_frequency_mae | 0.022062 | 0.002819 |
| recon_gradient_energy_ratio | 0.551067 | 0.026702 |
| gradient_energy_ratio_error | 0.448933 | 0.026702 |
| lesion_mae | 0.165110 | 0.080747 |
| lesion_boundary_mae | 0.189555 | 0.070779 |
| lesion_contrast_preservation_ratio | 0.942260 | 0.794658 |
| lesion_contrast_ratio_error | 0.450707 | 0.646806 |
| nonlesion_foreground_mae | 0.058398 | 0.010774 |

## Per-case metrics

| subject | MAE | SSIM | gradient ratio | boundary MAE | contrast ratio |
|---|---:|---:|---:|---:|---:|
| 001 | 0.0606 | 0.8293 | 0.5868 | 0.0937 | 0.5089 |
| 002 | 0.0628 | 0.7839 | 0.6212 | 0.1594 | 0.9463 |
| 069 | 0.0606 | 0.7828 | 0.5484 | 0.1295 | 0.8239 |
| 077 | 0.0793 | 0.8292 | 0.5815 | 0.1734 | 0.6544 |
| 125 | 0.0716 | 0.8073 | 0.5499 | 0.1381 | 0.7523 |
| 272 | 0.0482 | 0.8456 | 0.5358 | 0.2665 | 0.0851 |
| 275 | 0.0527 | 0.8249 | 0.5613 | 0.3506 | 1.2261 |
| 302 | 0.0559 | 0.8104 | 0.5330 | 0.1451 | 0.7007 |
| 306 | 0.0660 | 0.7681 | 0.5260 | 0.1985 | 0.9851 |
| 310 | 0.0663 | 0.8298 | 0.5234 | 0.2449 | 0.5854 |
| 393 | 0.0541 | 0.8606 | 0.5413 | 0.3040 | 0.7147 |
| 415 | 0.0611 | 0.8165 | 0.5613 | 0.1244 | 0.8328 |
| 436 | 0.0769 | 0.7579 | 0.5265 | 0.1320 | 0.8814 |
| 449 | 0.0657 | 0.7879 | 0.5378 | 0.1685 | 3.7336 |
| 455 | 0.0538 | 0.8198 | 0.5544 | 0.1932 | 0.4614 |
| 457 | 0.0851 | 0.7220 | 0.5285 | 0.2110 | 1.1841 |

## Interpretation

A gradient or contrast ratio is ideal near 1.0, not maximized without bound. Use the paired ablation summary to decide promotion; do not select a model from test metrics repeatedly.
