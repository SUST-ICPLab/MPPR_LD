# Step 14B Autoencoder Evaluation Report

- created_at: 2026-06-26T21:20:18
- checkpoint: code\ultra\14b_high_quality_autoencoder\outputs\step14b_hq_gradfreq_50ep_bc24\checkpoints\best.pt
- eval_split: val
- cases: 12

## Core Metrics

- mae_mean: 0.027497
- rmse_mean: 0.076075
- pearson_corr_mean: 0.988776
- ssim3d_global_mean: 0.988681
- gradient_mae_mean: 0.016851
- high_frequency_mae_mean: 0.016185
- recon_gradient_energy_ratio_mean: 0.797569
- lesion_mae_mean: 0.092604
- nonlesion_foreground_mae_mean: 0.024388
- lesion_to_nonlesion_mae_ratio_mean: 3.794494
- lesion_boundary_mae_mean: 0.094998

## Per-case Summary

| subject | dataset | MAE | RMSE | Corr | SSIM | Grad ratio | Lesion MAE | Boundary MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | BONBID_HIE | 0.0240 | 0.0751 | 0.9880 | 0.9879 | 0.8360 | 0.0454 | 0.0770 |
| 355 | BONBID_HIE | 0.0233 | 0.0650 | 0.9922 | 0.9922 | 0.7836 | 0.0761 | 0.0729 |
| 306 | BONBID_HIE | 0.0291 | 0.0811 | 0.9883 | 0.9882 | 0.7805 | 0.0618 | 0.0941 |
| 263 | BONBID_HIE | 0.0202 | 0.0618 | 0.9932 | 0.9931 | 0.7844 | 0.0906 | 0.0824 |
| 309 | BONBID_HIE | 0.0234 | 0.0711 | 0.9905 | 0.9905 | 0.7875 | 0.1694 | 0.1287 |
| 299 | BONBID_HIE | 0.0286 | 0.0746 | 0.9898 | 0.9897 | 0.7870 | 0.0544 | 0.0583 |
| 323 | BONBID_HIE | 0.0277 | 0.0760 | 0.9909 | 0.9908 | 0.7797 | 0.0986 | 0.0999 |
| 275 | BONBID_HIE | 0.0302 | 0.0785 | 0.9873 | 0.9872 | 0.7965 | 0.1892 | 0.1380 |
| 064 | BONBID_HIE | 0.0244 | 0.0682 | 0.9887 | 0.9887 | 0.8326 | 0.0627 | 0.0854 |
| 348 | BONBID_HIE | 0.0262 | 0.0701 | 0.9925 | 0.9924 | 0.7653 | 0.1056 | 0.1045 |
| 125 | BONBID_HIE | 0.0273 | 0.0850 | 0.9893 | 0.9891 | 0.8277 | 0.0583 | 0.0647 |
| 072 | BONBID_HIE | 0.0454 | 0.1065 | 0.9747 | 0.9743 | 0.8101 | 0.0991 | 0.1340 |

## Interpretation

Compare these values with Step 14A / Step 8 reconstruction metrics. Step 14B is useful only if it improves lesion-region error, boundary error, and gradient-energy preservation without destabilizing global reconstruction.
