# Step 14C Reconstruction Evaluation

- Checkpoint: `code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c4_s32/best.pt`
- Split: fixed Step18 `test` (16 cases)
- Decode source: deterministic posterior mean (`mu`)
- Latent shape: `[4, 32, 32, 32]`

## Primary metrics

| metric | mean | SD |
|---|---:|---:|
| mae | 0.039926 | 0.004538 |
| rmse | 0.092937 | 0.006982 |
| ssim3d_local | 0.909073 | 0.012806 |
| gradient_mae | 0.024087 | 0.002805 |
| high_frequency_mae | 0.019497 | 0.002276 |
| recon_gradient_energy_ratio | 0.732840 | 0.020217 |
| gradient_energy_ratio_error | 0.267160 | 0.020217 |
| lesion_mae | 0.082521 | 0.034491 |
| lesion_boundary_mae | 0.096943 | 0.037485 |
| lesion_contrast_preservation_ratio | 0.944387 | 0.174966 |
| lesion_contrast_ratio_error | 0.134303 | 0.121129 |
| nonlesion_foreground_mae | 0.036047 | 0.004237 |

## Per-case metrics

| subject | MAE | SSIM | gradient ratio | boundary MAE | contrast ratio |
|---|---:|---:|---:|---:|---:|
| 001 | 0.0342 | 0.9155 | 0.7852 | 0.0516 | 0.9039 |
| 002 | 0.0439 | 0.8874 | 0.7340 | 0.0874 | 0.8740 |
| 069 | 0.0447 | 0.8861 | 0.7244 | 0.0809 | 0.9672 |
| 077 | 0.0427 | 0.9160 | 0.7609 | 0.0910 | 1.1311 |
| 125 | 0.0344 | 0.9117 | 0.7437 | 0.0679 | 0.9125 |
| 272 | 0.0399 | 0.9282 | 0.7344 | 0.1409 | 0.6896 |
| 275 | 0.0335 | 0.9114 | 0.7308 | 0.1631 | 1.0401 |
| 302 | 0.0386 | 0.9111 | 0.7133 | 0.0663 | 0.9039 |
| 306 | 0.0442 | 0.8964 | 0.7044 | 0.1141 | 0.9108 |
| 310 | 0.0482 | 0.9157 | 0.7216 | 0.1258 | 0.8884 |
| 393 | 0.0347 | 0.9320 | 0.7402 | 0.1716 | 1.1695 |
| 415 | 0.0345 | 0.9104 | 0.7504 | 0.0739 | 1.0108 |
| 436 | 0.0392 | 0.8981 | 0.7129 | 0.0655 | 0.9707 |
| 449 | 0.0420 | 0.9096 | 0.7283 | 0.1015 | 0.5336 |
| 455 | 0.0425 | 0.9161 | 0.7211 | 0.1005 | 0.9262 |
| 457 | 0.0417 | 0.8996 | 0.7199 | 0.0490 | 1.2781 |

## Interpretation

A gradient or contrast ratio is ideal near 1.0, not maximized without bound. Use the paired ablation summary to decide promotion; do not select a model from test metrics repeatedly.
