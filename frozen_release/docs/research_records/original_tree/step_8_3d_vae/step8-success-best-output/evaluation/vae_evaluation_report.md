# Step 8 VAE Evaluation Report

## Training Summary

- epochs: 500
- best_epoch: 304
- best_val_loss: 0.0320612215436995
- best_val_recon_l1: 0.0317943108578523
- best_val_kl: 2.669111649195353
- last_epoch: 500
- last_train_loss: 0.02183202761366512
- last_val_loss: 0.035334191750735044
- last_train_recon_l1: 0.02155482644836108
- last_val_recon_l1: 0.03505350214739641
- last_train_kl: 2.7720125877495967
- last_val_kl: 2.8068963289260864
- generalization_gap_last: 0.013502164137069925

## Reconstruction Metrics

- mae_mean: 0.044136
- rmse_mean: 0.105341
- psnr_mean: 25.600408
- pearson_corr_mean: 0.978891
- ssim3d_global_mean: 0.978309
- foreground_dice_mean: 0.990567
- lesion_mae_mean: 0.104034
- nonlesion_mae_mean: 0.040709
- lesion_contrast_preservation_ratio_mean: 1.065401

## Per-Case Summary

| subject | MAE | RMSE | Corr | SSIM | FG Dice | Lesion MAE | Contrast Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 069 | 0.0480 | 0.1077 | 0.9781 | 0.9773 | 0.9905 | 0.0853 | 1.0868 |
| 331 | 0.0311 | 0.0943 | 0.9852 | 0.9853 | 0.9918 | 0.1258 | 1.0527 |
| 070 | 0.0451 | 0.1006 | 0.9825 | 0.9820 | 0.9902 | 0.0930 | 1.0163 |
| 072 | 0.0524 | 0.1187 | 0.9698 | 0.9687 | 0.9897 | 0.1120 | 1.1058 |
