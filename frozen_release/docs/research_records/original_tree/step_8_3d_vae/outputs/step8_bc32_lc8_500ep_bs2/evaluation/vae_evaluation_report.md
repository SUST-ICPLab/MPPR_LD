# Step 8 VAE Evaluation Report

## Training Summary

- epochs: 500
- best_epoch: 473
- best_val_loss: 0.03297384548932314
- best_val_recon_l1: 0.032708524726331234
- best_val_kl: 2.6532158851623535
- last_epoch: 500
- last_train_loss: 0.028187927535989067
- last_val_loss: 0.03375987336039543
- last_train_recon_l1: 0.027915486388585785
- last_val_recon_l1: 0.03348959609866142
- last_train_kl: 2.72441105409102
- last_val_kl: 2.7027639150619507
- generalization_gap_last: 0.005571945824406364

## Reconstruction Metrics

- mae_mean: 0.035245
- rmse_mean: 0.092606
- psnr_mean: 26.757500
- pearson_corr_mean: 0.983958
- ssim3d_global_mean: 0.983915
- foreground_dice_mean: 0.990489
- lesion_mae_mean: 0.139446
- nonlesion_mae_mean: 0.033951
- lesion_contrast_preservation_ratio_mean: 0.698290

## Per-Case Summary

| subject | MAE | RMSE | Corr | SSIM | FG Dice | Lesion MAE | Contrast Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 069 | 0.0449 | 0.1041 | 0.9784 | 0.9783 | 0.9896 | 0.0734 | 0.8277 |
| 331 | 0.0284 | 0.0925 | 0.9857 | 0.9858 | 0.9902 | 0.2004 | 0.2308 |
| 070 | 0.0444 | 0.0986 | 0.9828 | 0.9826 | 0.9899 | 0.0934 | 0.8496 |
| 072 | 0.0501 | 0.1122 | 0.9714 | 0.9713 | 0.9896 | 0.0929 | 0.9426 |
| 309 | 0.0281 | 0.0799 | 0.9881 | 0.9881 | 0.9906 | 0.2873 | 0.4980 |
| 359 | 0.0248 | 0.0737 | 0.9915 | 0.9915 | 0.9911 | 0.1202 | 1.1045 |
| 214 | 0.0309 | 0.0895 | 0.9859 | 0.9860 | 0.9926 | 0.1853 | 0.3323 |
| 125 | 0.0303 | 0.0902 | 0.9878 | 0.9878 | 0.9903 | 0.0627 | 0.8008 |
