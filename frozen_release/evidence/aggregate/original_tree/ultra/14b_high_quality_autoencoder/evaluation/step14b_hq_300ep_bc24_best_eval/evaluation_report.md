# Step 14B Autoencoder Evaluation Report

- created_at: 2026-06-26T18:31:10
- checkpoint: code\ultra\14b_high_quality_autoencoder\outputs\step14b_hq_300ep_bc24\checkpoints\best.pt
- eval_split: val
- cases: 12

## Core Metrics

- mae_mean: 0.027932
- rmse_mean: 0.076166
- pearson_corr_mean: 0.988702
- ssim3d_global_mean: 0.988649
- gradient_mae_mean: 0.016834
- high_frequency_mae_mean: 0.016303
- recon_gradient_energy_ratio_mean: 0.792383
- lesion_mae_mean: 0.093816
- nonlesion_foreground_mae_mean: 0.025106
- lesion_to_nonlesion_mae_ratio_mean: 3.735414
- lesion_boundary_mae_mean: 0.095867

## Per-case Summary

| subject | dataset | MAE | RMSE | Corr | SSIM | Grad ratio | Lesion MAE | Boundary MAE |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 101 | BONBID_HIE | 0.0261 | 0.0761 | 0.9877 | 0.9875 | 0.8302 | 0.0496 | 0.0781 |
| 355 | BONBID_HIE | 0.0232 | 0.0649 | 0.9922 | 0.9922 | 0.7794 | 0.0806 | 0.0722 |
| 306 | BONBID_HIE | 0.0306 | 0.0820 | 0.9880 | 0.9879 | 0.7804 | 0.0649 | 0.0956 |
| 263 | BONBID_HIE | 0.0211 | 0.0615 | 0.9932 | 0.9932 | 0.7787 | 0.0963 | 0.0829 |
| 309 | BONBID_HIE | 0.0261 | 0.0719 | 0.9904 | 0.9904 | 0.7816 | 0.1609 | 0.1271 |
| 299 | BONBID_HIE | 0.0292 | 0.0744 | 0.9899 | 0.9898 | 0.7835 | 0.0543 | 0.0588 |
| 323 | BONBID_HIE | 0.0283 | 0.0757 | 0.9909 | 0.9910 | 0.7746 | 0.0908 | 0.1009 |
| 275 | BONBID_HIE | 0.0285 | 0.0795 | 0.9870 | 0.9869 | 0.7923 | 0.2085 | 0.1450 |
| 064 | BONBID_HIE | 0.0256 | 0.0675 | 0.9889 | 0.9889 | 0.8178 | 0.0622 | 0.0848 |
| 348 | BONBID_HIE | 0.0253 | 0.0696 | 0.9926 | 0.9926 | 0.7647 | 0.1037 | 0.1052 |
| 125 | BONBID_HIE | 0.0271 | 0.0856 | 0.9891 | 0.9890 | 0.8196 | 0.0602 | 0.0642 |
| 072 | BONBID_HIE | 0.0439 | 0.1053 | 0.9745 | 0.9745 | 0.8057 | 0.0938 | 0.1357 |

## Interpretation

Compare these values with Step 14A / Step 8 reconstruction metrics. Step 14B is useful only if it improves lesion-region error, boundary error, and gradient-energy preservation without destabilizing global reconstruction.
