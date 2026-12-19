# Step16C Stage2 base24 vs base40 单种子容量消融

## 合同判定

- 状态：`CONTROLLED_SINGLE_SEED_CAPACITY_ABLATION_REQUIRES_HUMAN_VISUAL_REVIEW`
- 唯一改变的模型参数：`base_channels=24 -> 40`。
- 两边训练 seed 均为 `20260726`，最大400 epochs并使用同一早停合同，physical/effective batch均为1/4。
- 两边使用完全相同的10例validation、DDIM100、CFG1.0、FP32及oracle/end-to-end采样seed。
- 16例test未访问；本消融不用于事后重新选择已预注册的base40主线。
- 随机生成图像不是对应真实病例的配对预测，因此没有计算paired MAE/PSNR/SSIM。

## 数值摘要

| metric | base24 | base40 | base40-base24 |
|---|---:|---:|---:|
| `best_fixed_mixed_selection_score` | 0.31264 | 0.285278 | -0.027362 |
| `best_epoch` | 400 | 400 | +0 |
| `q_max_abs` | 5.55068e-07 | 4.54485e-07 | -1.00583e-07 |
| `oracle_manifold_fraction` | 1 | 1 | +0 |
| `end_to_end_manifold_fraction` | 1 | 1 | +0 |
| `minimum_generated_nn_train` | 1.18489 | 1.18168 | -0.00321281 |
| `within_condition_diversity_median` | 0.889448 | 0.835494 | -0.0539539 |
| `lesion_response_ratio_median` | 8.24618 | 7.98035 | -0.26583 |
| `lesion_response_fraction_gt_1` | 0.8 | 0.8 | +0 |
| `oracle_gradient_median` | 0.0275963 | 0.0274088 | -0.00018752 |
| `end_to_end_gradient_median` | 0.027259 | 0.0265352 | -0.000723783 |
| `oracle_gradient_gap_to_true_full` | 0.00131064 | 0.00112312 | -0.00018752 |
| `end_to_end_gradient_gap_to_true_full` | 0.000973269 | 0.000249486 | -0.000723783 |
| `oracle_support_mae_median` | 0.240489 | 0.240353 | -0.000135899 |
| `end_to_end_support_mae_median` | 0.259998 | 0.257647 | -0.00235081 |
| `end_to_end_support_dice_median` | 0.622774 | 0.624335 | +0.00156075 |
| `end_to_end_support_own_vs_shifted_mae_margin` | 0.0655213 | 0.0658832 | +0.00036189 |

## 解释边界

训练selection score只说明固定validation去噪目标上的拟合；numeric audit说明样本是否满足预注册分布、Q约束、结构和条件响应门槛；最终图像质量仍必须逐病例检查三视图。不得只凭单一数值或单张最好看的图宣布胜者。

本比较是同seed容量消融，不是两个独立重复。base40是否可进入正式双seed promotion，仍取决于base40 seed20260726自己的numeric/visual gate，以及之后完全相同配置的seed20260727。

## 输出图

- `training_curve_comparison.png`：相同固定validation噪声下的mixed selection score。
- `capacity_sagittal.png`、`capacity_coronal.png`、`capacity_axial.png`：每个validation病例的base24/base40 oracle和end-to-end并排图。

base24 checkpoint: `8DECEEF7E81A955312ACF7C839A86C3A1F2820B04DB878DBB17CC1C3048E0D6E`

base40 checkpoint: `753C72A16E2092DC09158A96F5B3C84F762C12658D179E23C876E3CFE2D25B7D`
