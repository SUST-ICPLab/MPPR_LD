# Step 14B Autoencoder Evaluation Report

- created_at: 2026-06-25T21:26:35
- checkpoint: code\ultra\14b_high_quality_autoencoder\outputs\step14b_smoke_codex\checkpoints\best.pt
- eval_split: val
- cases: 2

## Core Metrics

- mae_mean: 0.031570
- rmse_mean: 0.077221
- pearson_corr_mean: 0.989786
- ssim3d_global_mean: 0.988783
- gradient_mae_mean: 0.015395
- high_frequency_mae_mean: 0.015828
- recon_gradient_energy_ratio_mean: 0.793618
- lesion_mae_mean: 0.107916
- nonlesion_foreground_mae_mean: 0.027675
- lesion_to_nonlesion_mae_ratio_mean: 3.908326
- lesion_boundary_mae_mean: 0.098446

## Per-case Summary

| subject | dataset | MAE | RMSE | Corr | SSIM | Grad ratio | Lesion MAE | Boundary MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | BONBID_HIE | 0.0331 | 0.0816 | 0.9878 | 0.9868 | 0.8193 | 0.1053 | 0.1021 |
| 355 | BONBID_HIE | 0.0301 | 0.0729 | 0.9918 | 0.9908 | 0.7679 | 0.1106 | 0.0948 |

## Interpretation

Compare these values with Step 14A / Step 8 reconstruction metrics. Step 14B is useful only if it improves lesion-region error, boundary error, and gradient-energy preservation without destabilizing global reconstruction.
