# Step 14B Autoencoder Evaluation Report

- created_at: 2026-06-26T22:20:07
- checkpoint: code\ultra\14b_high_quality_autoencoder\outputs\step14b_hq_mu_gradfreq_50ep_bc24\checkpoints\best.pt
- eval_split: val
- cases: 12

## Core Metrics

- mae_mean: 0.027536
- rmse_mean: 0.075823
- pearson_corr_mean: 0.988839
- ssim3d_global_mean: 0.988739
- gradient_mae_mean: 0.016799
- high_frequency_mae_mean: 0.016104
- recon_gradient_energy_ratio_mean: 0.788857
- lesion_mae_mean: 0.094862
- nonlesion_foreground_mae_mean: 0.024423
- lesion_to_nonlesion_mae_ratio_mean: 3.866783
- lesion_boundary_mae_mean: 0.095961

## Per-case Summary

| subject | dataset | MAE | RMSE | Corr | SSIM | Grad ratio | Lesion MAE | Boundary MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | BONBID_HIE | 0.0240 | 0.0748 | 0.9880 | 0.9880 | 0.8310 | 0.0453 | 0.0762 |
| 355 | BONBID_HIE | 0.0243 | 0.0652 | 0.9922 | 0.9921 | 0.7722 | 0.0837 | 0.0754 |
| 306 | BONBID_HIE | 0.0302 | 0.0812 | 0.9882 | 0.9882 | 0.7748 | 0.0614 | 0.0946 |
| 263 | BONBID_HIE | 0.0210 | 0.0618 | 0.9932 | 0.9931 | 0.7771 | 0.0896 | 0.0831 |
| 309 | BONBID_HIE | 0.0244 | 0.0707 | 0.9906 | 0.9906 | 0.7796 | 0.1708 | 0.1306 |
| 299 | BONBID_HIE | 0.0283 | 0.0746 | 0.9898 | 0.9897 | 0.7810 | 0.0557 | 0.0591 |
| 323 | BONBID_HIE | 0.0280 | 0.0757 | 0.9910 | 0.9909 | 0.7767 | 0.0981 | 0.0990 |
| 275 | BONBID_HIE | 0.0285 | 0.0779 | 0.9873 | 0.9873 | 0.7853 | 0.2062 | 0.1423 |
| 064 | BONBID_HIE | 0.0237 | 0.0678 | 0.9888 | 0.9888 | 0.8093 | 0.0624 | 0.0853 |
| 348 | BONBID_HIE | 0.0266 | 0.0698 | 0.9926 | 0.9925 | 0.7633 | 0.1081 | 0.1081 |
| 125 | BONBID_HIE | 0.0263 | 0.0842 | 0.9894 | 0.9893 | 0.8196 | 0.0584 | 0.0631 |
| 072 | BONBID_HIE | 0.0451 | 0.1061 | 0.9748 | 0.9744 | 0.7963 | 0.0986 | 0.1348 |

## Interpretation

Compare these values with Step 14A / Step 8 reconstruction metrics. Step 14B is useful only if it improves lesion-region error, boundary error, and gradient-energy preservation without destabilizing global reconstruction.
