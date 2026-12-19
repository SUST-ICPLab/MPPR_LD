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

- mae_mean: 0.034106
- rmse_mean: 0.090258
- psnr_mean: 26.977922
- pearson_corr_mean: 0.984526
- ssim3d_global_mean: 0.984504
- foreground_dice_mean: 0.990726
- lesion_mae_mean: 0.124760
- nonlesion_mae_mean: 0.032905
- lesion_contrast_preservation_ratio_mean: 0.689453

## Per-Case Summary

| subject | MAE | RMSE | Corr | SSIM | FG Dice | Lesion MAE | Contrast Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 069 | 0.0442 | 0.1023 | 0.9788 | 0.9786 | 0.9902 | 0.0687 | 0.8044 |
| 331 | 0.0282 | 0.0905 | 0.9863 | 0.9863 | 0.9901 | 0.1797 | 0.2603 |
| 070 | 0.0430 | 0.0953 | 0.9835 | 0.9834 | 0.9907 | 0.0873 | 0.7911 |
| 072 | 0.0472 | 0.1078 | 0.9726 | 0.9727 | 0.9905 | 0.0872 | 0.8636 |
| 309 | 0.0263 | 0.0779 | 0.9886 | 0.9886 | 0.9901 | 0.2329 | 0.5621 |
| 359 | 0.0246 | 0.0718 | 0.9919 | 0.9919 | 0.9907 | 0.1163 | 1.1120 |
| 214 | 0.0303 | 0.0871 | 0.9864 | 0.9865 | 0.9925 | 0.1648 | 0.3241 |
| 125 | 0.0291 | 0.0894 | 0.9881 | 0.9879 | 0.9910 | 0.0612 | 0.7981 |
