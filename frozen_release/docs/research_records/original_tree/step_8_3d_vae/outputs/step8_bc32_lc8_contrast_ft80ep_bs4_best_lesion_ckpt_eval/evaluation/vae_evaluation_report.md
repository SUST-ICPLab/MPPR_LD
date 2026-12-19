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

- mae_mean: 0.034773
- rmse_mean: 0.090519
- psnr_mean: 26.950279
- pearson_corr_mean: 0.984515
- ssim3d_global_mean: 0.984545
- foreground_dice_mean: 0.990704
- lesion_mae_mean: 0.122655
- nonlesion_mae_mean: 0.033609
- lesion_contrast_preservation_ratio_mean: 0.738551

## Per-Case Summary

| subject | MAE | RMSE | Corr | SSIM | FG Dice | Lesion MAE | Contrast Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| 069 | 0.0456 | 0.1024 | 0.9788 | 0.9788 | 0.9905 | 0.0694 | 0.8513 |
| 331 | 0.0294 | 0.0909 | 0.9862 | 0.9863 | 0.9899 | 0.1721 | 0.2693 |
| 070 | 0.0439 | 0.0963 | 0.9833 | 0.9832 | 0.9909 | 0.0866 | 0.8520 |
| 072 | 0.0479 | 0.1074 | 0.9729 | 0.9731 | 0.9908 | 0.0866 | 0.9137 |
| 309 | 0.0258 | 0.0784 | 0.9885 | 0.9885 | 0.9897 | 0.2164 | 0.7395 |
| 359 | 0.0255 | 0.0723 | 0.9918 | 0.9918 | 0.9902 | 0.1275 | 1.0075 |
| 214 | 0.0305 | 0.0875 | 0.9864 | 0.9864 | 0.9924 | 0.1608 | 0.4071 |
| 125 | 0.0295 | 0.0890 | 0.9882 | 0.9882 | 0.9912 | 0.0618 | 0.8681 |
