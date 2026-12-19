# Step 8 VAE Evaluation Report

## Training Summary

- epochs: 500
- best_epoch: 374
- best_val_loss: 0.03186033262560765
- best_val_recon_l1: 0.03159223465869824
- best_val_kl: 2.6809767882029214
- last_epoch: 500
- last_train_loss: 0.025431391529061577
- last_val_loss: 0.03512702199319998
- last_train_recon_l1: 0.025150890659653778
- last_val_recon_l1: 0.03485301726808151
- last_train_kl: 2.8050091483376245
- last_val_kl: 2.7400502363840737
- generalization_gap_last: 0.009695630464138405

## Reconstruction Metrics

- mae_mean: 0.041331
- rmse_mean: 0.104144
- psnr_mean: 25.697578
- pearson_corr_mean: 0.978285
- ssim3d_global_mean: 0.978222
- foreground_dice_mean: 0.990777
- lesion_mae_mean: 0.109716
- nonlesion_mae_mean: 0.038035
- lesion_contrast_preservation_ratio_mean: 0.728117

## Per-Case Summary

| subject | MAE | RMSE | Corr | SSIM | FG Dice | Lesion MAE | Contrast Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 069 | 0.0403 | 0.1040 | 0.9778 | 0.9779 | 0.9907 | 0.0695 | 0.8020 |
| 331 | 0.0324 | 0.0949 | 0.9849 | 0.9848 | 0.9911 | 0.1683 | 0.6357 |
| 070 | 0.0421 | 0.0994 | 0.9821 | 0.9820 | 0.9909 | 0.0919 | 0.6771 |
| 072 | 0.0504 | 0.1182 | 0.9683 | 0.9682 | 0.9905 | 0.1092 | 0.7976 |
