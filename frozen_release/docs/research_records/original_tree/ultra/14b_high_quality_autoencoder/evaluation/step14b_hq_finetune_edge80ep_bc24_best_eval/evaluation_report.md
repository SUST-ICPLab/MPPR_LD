# Step 14B Autoencoder Evaluation Report

- created_at: 2026-06-29T21:10:30
- checkpoint: code\ultra\14b_high_quality_autoencoder\outputs\step14b_hq_finetune_edge80ep_bc24\checkpoints\best.pt
- eval_split: val
- cases: 12

## Core Metrics

- mae_mean: 0.026806
- rmse_mean: 0.075501
- pearson_corr_mean: 0.988903
- ssim3d_global_mean: 0.988859
- gradient_mae_mean: 0.016739
- high_frequency_mae_mean: 0.016019
- recon_gradient_energy_ratio_mean: 0.800949
- lesion_mae_mean: 0.092251
- nonlesion_foreground_mae_mean: 0.023760
- lesion_to_nonlesion_mae_ratio_mean: 3.885834
- lesion_boundary_mae_mean: 0.095397

## Per-case Summary

| subject | dataset | MAE | RMSE | Corr | SSIM | Grad ratio | Lesion MAE | Boundary MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | BONBID_HIE | 0.0242 | 0.0751 | 0.9879 | 0.9879 | 0.8371 | 0.0463 | 0.0769 |
| 355 | BONBID_HIE | 0.0225 | 0.0642 | 0.9924 | 0.9924 | 0.7872 | 0.0773 | 0.0741 |
| 306 | BONBID_HIE | 0.0288 | 0.0808 | 0.9883 | 0.9883 | 0.7850 | 0.0617 | 0.0942 |
| 263 | BONBID_HIE | 0.0195 | 0.0609 | 0.9934 | 0.9934 | 0.7855 | 0.0819 | 0.0820 |
| 309 | BONBID_HIE | 0.0228 | 0.0704 | 0.9907 | 0.9907 | 0.7873 | 0.1698 | 0.1260 |
| 299 | BONBID_HIE | 0.0274 | 0.0741 | 0.9900 | 0.9899 | 0.7957 | 0.0530 | 0.0583 |
| 323 | BONBID_HIE | 0.0270 | 0.0751 | 0.9911 | 0.9911 | 0.7833 | 0.0925 | 0.0992 |
| 275 | BONBID_HIE | 0.0293 | 0.0786 | 0.9873 | 0.9872 | 0.7982 | 0.2025 | 0.1399 |
| 064 | BONBID_HIE | 0.0237 | 0.0680 | 0.9887 | 0.9888 | 0.8338 | 0.0622 | 0.0859 |
| 348 | BONBID_HIE | 0.0245 | 0.0688 | 0.9928 | 0.9927 | 0.7714 | 0.1063 | 0.1080 |
| 125 | BONBID_HIE | 0.0261 | 0.0842 | 0.9894 | 0.9893 | 0.8299 | 0.0582 | 0.0638 |
| 072 | BONBID_HIE | 0.0457 | 0.1058 | 0.9748 | 0.9746 | 0.8171 | 0.0953 | 0.1366 |

## Interpretation

Compare these values with Step 14A / Step 8 reconstruction metrics. Step 14B is useful only if it improves lesion-region error, boundary error, and gradient-energy preservation without destabilizing global reconstruction.
