# Step 14B Autoencoder Evaluation Report

- created_at: 2026-07-02T18:12:53
- checkpoint: code\ultra\14b_high_quality_autoencoder\outputs\step14b_hq_lesion_boundary60ep_bc24\checkpoints\best_lesion.pt
- eval_split: val
- cases: 12

## Core Metrics

- mae_mean: 0.027336
- rmse_mean: 0.076323
- pearson_corr_mean: 0.988705
- ssim3d_global_mean: 0.988561
- gradient_mae_mean: 0.016804
- high_frequency_mae_mean: 0.016027
- recon_gradient_energy_ratio_mean: 0.801192
- lesion_mae_mean: 0.092673
- nonlesion_foreground_mae_mean: 0.024295
- lesion_to_nonlesion_mae_ratio_mean: 3.802628
- lesion_boundary_mae_mean: 0.102217

## Per-case Summary

| subject | dataset | MAE | RMSE | Corr | SSIM | Grad ratio | Lesion MAE | Boundary MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | BONBID_HIE | 0.0247 | 0.0759 | 0.9877 | 0.9876 | 0.8363 | 0.0472 | 0.0798 |
| 355 | BONBID_HIE | 0.0233 | 0.0655 | 0.9922 | 0.9920 | 0.7872 | 0.0821 | 0.0810 |
| 306 | BONBID_HIE | 0.0292 | 0.0815 | 0.9882 | 0.9880 | 0.7870 | 0.0625 | 0.0965 |
| 263 | BONBID_HIE | 0.0203 | 0.0623 | 0.9932 | 0.9930 | 0.7886 | 0.0745 | 0.0909 |
| 309 | BONBID_HIE | 0.0240 | 0.0715 | 0.9904 | 0.9903 | 0.7897 | 0.1703 | 0.1560 |
| 299 | BONBID_HIE | 0.0283 | 0.0756 | 0.9897 | 0.9894 | 0.7915 | 0.0528 | 0.0626 |
| 323 | BONBID_HIE | 0.0277 | 0.0760 | 0.9909 | 0.9908 | 0.7873 | 0.0870 | 0.1008 |
| 275 | BONBID_HIE | 0.0293 | 0.0783 | 0.9871 | 0.9871 | 0.7971 | 0.2145 | 0.1541 |
| 064 | BONBID_HIE | 0.0241 | 0.0687 | 0.9885 | 0.9884 | 0.8275 | 0.0618 | 0.0868 |
| 348 | BONBID_HIE | 0.0252 | 0.0702 | 0.9926 | 0.9924 | 0.7769 | 0.1080 | 0.1157 |
| 125 | BONBID_HIE | 0.0268 | 0.0851 | 0.9893 | 0.9890 | 0.8354 | 0.0590 | 0.0677 |
| 072 | BONBID_HIE | 0.0452 | 0.1053 | 0.9747 | 0.9746 | 0.8097 | 0.0924 | 0.1346 |

## Interpretation

Compare these values with Step 14A / Step 8 reconstruction metrics. Step 14B is useful only if it improves lesion-region error, boundary error, and gradient-energy preservation without destabilizing global reconstruction.
