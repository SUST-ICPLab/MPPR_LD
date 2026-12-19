# Step 14B Autoencoder Evaluation Report

- created_at: 2026-07-02T18:12:17
- checkpoint: code\ultra\14b_high_quality_autoencoder\outputs\step14b_hq_lesion_boundary60ep_bc24\checkpoints\best.pt
- eval_split: val
- cases: 12

## Core Metrics

- mae_mean: 0.027010
- rmse_mean: 0.075863
- pearson_corr_mean: 0.988867
- ssim3d_global_mean: 0.988807
- gradient_mae_mean: 0.016747
- high_frequency_mae_mean: 0.016011
- recon_gradient_energy_ratio_mean: 0.796604
- lesion_mae_mean: 0.094042
- nonlesion_foreground_mae_mean: 0.023873
- lesion_to_nonlesion_mae_ratio_mean: 3.921596
- lesion_boundary_mae_mean: 0.095303

## Per-case Summary

| subject | dataset | MAE | RMSE | Corr | SSIM | Grad ratio | Lesion MAE | Boundary MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | BONBID_HIE | 0.0240 | 0.0749 | 0.9880 | 0.9881 | 0.8335 | 0.0470 | 0.0757 |
| 355 | BONBID_HIE | 0.0227 | 0.0645 | 0.9923 | 0.9923 | 0.7818 | 0.0803 | 0.0751 |
| 306 | BONBID_HIE | 0.0288 | 0.0811 | 0.9883 | 0.9883 | 0.7832 | 0.0620 | 0.0944 |
| 263 | BONBID_HIE | 0.0196 | 0.0612 | 0.9933 | 0.9933 | 0.7816 | 0.0868 | 0.0823 |
| 309 | BONBID_HIE | 0.0235 | 0.0707 | 0.9906 | 0.9907 | 0.7835 | 0.1609 | 0.1240 |
| 299 | BONBID_HIE | 0.0273 | 0.0743 | 0.9899 | 0.9899 | 0.7892 | 0.0555 | 0.0581 |
| 323 | BONBID_HIE | 0.0272 | 0.0755 | 0.9910 | 0.9910 | 0.7813 | 0.1023 | 0.0991 |
| 275 | BONBID_HIE | 0.0300 | 0.0792 | 0.9874 | 0.9871 | 0.7943 | 0.1998 | 0.1379 |
| 064 | BONBID_HIE | 0.0239 | 0.0681 | 0.9888 | 0.9888 | 0.8281 | 0.0642 | 0.0861 |
| 348 | BONBID_HIE | 0.0247 | 0.0694 | 0.9926 | 0.9926 | 0.7676 | 0.1112 | 0.1099 |
| 125 | BONBID_HIE | 0.0260 | 0.0845 | 0.9893 | 0.9893 | 0.8265 | 0.0581 | 0.0630 |
| 072 | BONBID_HIE | 0.0464 | 0.1069 | 0.9749 | 0.9743 | 0.8087 | 0.1004 | 0.1379 |

## Interpretation

Compare these values with Step 14A / Step 8 reconstruction metrics. Step 14B is useful only if it improves lesion-region error, boundary error, and gradient-energy preservation without destabilizing global reconstruction.
