# Step 14B Autoencoder Evaluation Report

- created_at: 2026-06-26T18:32:32
- checkpoint: code\ultra\14b_high_quality_autoencoder\outputs\step14b_hq_300ep_bc24\checkpoints\epoch_0025.pt
- eval_split: val
- cases: 12

## Core Metrics

- mae_mean: 0.029066
- rmse_mean: 0.078299
- pearson_corr_mean: 0.988157
- ssim3d_global_mean: 0.987993
- gradient_mae_mean: 0.017046
- high_frequency_mae_mean: 0.016413
- recon_gradient_energy_ratio_mean: 0.811507
- lesion_mae_mean: 0.092931
- nonlesion_foreground_mae_mean: 0.026002
- lesion_to_nonlesion_mae_ratio_mean: 3.636972
- lesion_boundary_mae_mean: 0.102211

## Per-case Summary

| subject | dataset | MAE | RMSE | Corr | SSIM | Grad ratio | Lesion MAE | Boundary MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | BONBID_HIE | 0.0254 | 0.0778 | 0.9872 | 0.9870 | 0.8526 | 0.0522 | 0.0868 |
| 355 | BONBID_HIE | 0.0262 | 0.0677 | 0.9917 | 0.9915 | 0.7953 | 0.0810 | 0.0777 |
| 306 | BONBID_HIE | 0.0310 | 0.0838 | 0.9875 | 0.9874 | 0.8022 | 0.0671 | 0.1011 |
| 263 | BONBID_HIE | 0.0214 | 0.0636 | 0.9928 | 0.9927 | 0.7978 | 0.0806 | 0.0927 |
| 309 | BONBID_HIE | 0.0225 | 0.0723 | 0.9902 | 0.9902 | 0.7975 | 0.1691 | 0.1361 |
| 299 | BONBID_HIE | 0.0311 | 0.0782 | 0.9891 | 0.9886 | 0.7998 | 0.0567 | 0.0684 |
| 323 | BONBID_HIE | 0.0301 | 0.0789 | 0.9903 | 0.9900 | 0.7955 | 0.0907 | 0.1080 |
| 275 | BONBID_HIE | 0.0314 | 0.0797 | 0.9868 | 0.9867 | 0.8049 | 0.1879 | 0.1403 |
| 064 | BONBID_HIE | 0.0248 | 0.0704 | 0.9879 | 0.9879 | 0.8387 | 0.0629 | 0.0892 |
| 348 | BONBID_HIE | 0.0274 | 0.0722 | 0.9921 | 0.9919 | 0.7863 | 0.1085 | 0.1143 |
| 125 | BONBID_HIE | 0.0294 | 0.0872 | 0.9888 | 0.9885 | 0.8436 | 0.0638 | 0.0750 |
| 072 | BONBID_HIE | 0.0481 | 0.1077 | 0.9735 | 0.9734 | 0.8241 | 0.0947 | 0.1370 |

## Interpretation

Compare these values with Step 14A / Step 8 reconstruction metrics. Step 14B is useful only if it improves lesion-region error, boundary error, and gradient-energy preservation without destabilizing global reconstruction.
