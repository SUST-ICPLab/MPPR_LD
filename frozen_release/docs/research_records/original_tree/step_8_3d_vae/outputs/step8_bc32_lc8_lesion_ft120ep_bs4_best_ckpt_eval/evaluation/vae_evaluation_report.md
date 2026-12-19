# Step 8 VAE Evaluation Report

## Training Summary

- epochs: 120
- best_epoch: 89
- best_val_loss: 0.06012696772813797
- best_val_recon_l1: 0.03422492928802967
- best_val_kl: 3.03020703792572
- last_epoch: 120
- last_train_loss: 0.046207034452395004
- last_val_loss: 0.060779355466365814
- last_train_recon_l1: 0.025580259717323563
- last_val_recon_l1: 0.03480347711592913
- last_train_kl: 3.0797732309861616
- last_val_kl: 3.0518476963043213
- generalization_gap_last: 0.01457232101397081

## Reconstruction Metrics

- mae_mean: 0.033895
- rmse_mean: 0.090569
- psnr_mean: 26.948864
- pearson_corr_mean: 0.984400
- ssim3d_global_mean: 0.984396
- foreground_dice_mean: 0.990720
- lesion_mae_mean: 0.127606
- nonlesion_mae_mean: 0.032586
- lesion_contrast_preservation_ratio_mean: 0.659097

## Per-Case Summary

| subject | MAE | RMSE | Corr | SSIM | FG Dice | Lesion MAE | Contrast Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 069 | 0.0438 | 0.1020 | 0.9788 | 0.9787 | 0.9903 | 0.0680 | 0.7890 |
| 331 | 0.0278 | 0.0908 | 0.9862 | 0.9863 | 0.9900 | 0.1748 | 0.2953 |
| 070 | 0.0421 | 0.0956 | 0.9833 | 0.9832 | 0.9908 | 0.0860 | 0.7759 |
| 072 | 0.0480 | 0.1093 | 0.9719 | 0.9721 | 0.9905 | 0.0923 | 0.8226 |
| 309 | 0.0267 | 0.0783 | 0.9885 | 0.9885 | 0.9900 | 0.2434 | 0.5238 |
| 359 | 0.0244 | 0.0722 | 0.9918 | 0.9918 | 0.9905 | 0.1175 | 0.9189 |
| 214 | 0.0299 | 0.0870 | 0.9865 | 0.9866 | 0.9926 | 0.1769 | 0.3301 |
| 125 | 0.0285 | 0.0893 | 0.9881 | 0.9880 | 0.9911 | 0.0619 | 0.8172 |
