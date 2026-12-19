# Step 8 VAE Evaluation Report

## Training Summary

- epochs: 80
- best_epoch: 31
- best_val_loss: 0.08353999629616737
- best_val_recon_l1: 0.0351939732208848
- best_val_kl: 2.671273708343506
- last_epoch: 80
- last_train_loss: 0.05542341010137038
- last_val_loss: 0.08862385898828506
- last_train_recon_l1: 0.027562255717136643
- last_val_recon_l1: 0.03476599510759115
- last_train_kl: 2.292443622242321
- last_val_kl: 2.2577227354049683
- generalization_gap_last: 0.03320044888691469

## Reconstruction Metrics

- mae_mean: 0.035242
- rmse_mean: 0.091347
- psnr_mean: 26.871712
- pearson_corr_mean: 0.984204
- ssim3d_global_mean: 0.984224
- foreground_dice_mean: 0.990702
- lesion_mae_mean: 0.122829
- nonlesion_mae_mean: 0.034053
- lesion_contrast_preservation_ratio_mean: 0.766250

## Per-Case Summary

| subject | MAE | RMSE | Corr | SSIM | FG Dice | Lesion MAE | Contrast Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 069 | 0.0462 | 0.1031 | 0.9785 | 0.9784 | 0.9905 | 0.0689 | 0.8661 |
| 331 | 0.0296 | 0.0915 | 0.9860 | 0.9861 | 0.9899 | 0.1694 | 0.2967 |
| 070 | 0.0449 | 0.0979 | 0.9827 | 0.9826 | 0.9909 | 0.0896 | 0.8681 |
| 072 | 0.0483 | 0.1085 | 0.9723 | 0.9725 | 0.9908 | 0.0881 | 0.9417 |
| 309 | 0.0261 | 0.0790 | 0.9883 | 0.9883 | 0.9897 | 0.2169 | 0.7331 |
| 359 | 0.0260 | 0.0731 | 0.9916 | 0.9917 | 0.9902 | 0.1281 | 1.1045 |
| 214 | 0.0305 | 0.0880 | 0.9862 | 0.9863 | 0.9924 | 0.1553 | 0.4181 |
| 125 | 0.0303 | 0.0897 | 0.9880 | 0.9880 | 0.9912 | 0.0664 | 0.9016 |
