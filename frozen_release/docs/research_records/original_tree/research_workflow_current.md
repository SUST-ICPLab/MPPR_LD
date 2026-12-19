# 当前科研 Workflow：面向早产儿脑 MRI 的正常/病灶双状态条件可控生成学习

更新时间：2026-07-29（Step19A 已晋级，Step19B 外部解剖预训练生成分支已实现并完成本地运行验证）

## 1. 当前课题定位

本课题的最终定位是：

```text
面向早产儿脑 MRI 的正常/病灶双状态条件可控生成学习方法研究
```

最终模型必须同时支持：

```text
lesion_state = 0 -> 生成无病灶的早产儿脑 MRI
lesion_state = 1 -> 生成有病灶的早产儿脑 MRI
```

在病灶状态下，还应进一步控制病灶位置、范围、数量、严重程度或空间mask。孕周/出生后年龄、模态和数据域
也应作为显式条件或分支，而不能与病灶状态混为同一个隐含变量。

当前BONBID-HIE主线是具备专家lesion mask的HIE/脑损伤生成基线，用于建立病灶条件控制、可审计生成与
下游验证方法；它本身不能单独证明完整的“早产儿正常/病灶双状态生成”目标。dHCP正常新生儿T2w和FeTA胎儿
T2w将来可用于解剖/发育先验，但病灶状态与成像模态必须解耦后才能进入统一最终模型。

当前核心研究问题：

```text
能否联合早产儿/新生儿脑MRI的正常解剖数据与带病灶标注的脑损伤数据，
训练一个显式解耦年龄、模态、解剖和病灶状态的条件生成模型，
既能生成合理的无病灶早产儿脑MRI，也能生成具有可控病灶区域的早产儿脑MRI，
并证明这些样本具有真实分布合理性和下游学习价值？
```

## 2. 当前总进度

项目早期 Step10 以后已继续推进并完成 Step18 主线闭合；当前独立研究分支已经完成到：

```text
Step19A：外部 dHCP/FeTA 解剖预训练对 BONBID 新生儿 ADC 重建的两种子消融已 PROMOTED。
Step19B：冻结迁移自编码器的生成集成代码已实现，本地转换/66例导出/数据审计/Stage1 smoke 已通过。
```

下一阶段应该进入：

```text
服务器 Step19B：从权重转换与严格数值等价审计开始，逐门推进到 Stage1/Stage2 validation promotion。
```

不得复用旧 Step16C diffusion checkpoint；新自编码器改变了潜变量分布，Stage1 与 Stage2 都必须从随机初始化重训。

## 3. 已完成内容

### Step 6：Lesion Prior Modeling

状态：已完成。

主要产物：

```text
code/step_6_lesion_prior_modeling/outputs/summary.json
code/step_6_lesion_prior_modeling/outputs/lesion_prior_bank.json
code/step_6_lesion_prior_modeling/outputs/lesion_case_features.csv
code/step_6_lesion_prior_modeling/outputs/lesion_component_features.csv
```

关键结果：

```text
case_count: 82
positive_lesion_case_count: 82
lesion_volume_mm3 median: 3042.5
lesion_number median: 7
pattern_distribution: focal / multifocal / diffuse
severity_distribution: mild / moderate / severe
```

科研意义：

```text
证明 BONBID-HIE lesion mask 可以提供病灶体积、数量、空间分布、严重程度等先验。
这些先验支撑后续 lesion-conditioned generation 的合理性。
```

### Step 7.1：Traditional Augmentation Baseline

状态：已完成。

结果：

```text
total_augmented_samples: 164
qc_pass: 160
qc_fail: 4
```

科研定位：

```text
作为弱 baseline，用来说明普通图像增强不能真正生成新的、可控的病理模式。
```

### Step 7.2：Lesion Copy-Paste Baseline

状态：已完成，但存在失败样本。

结果：

```text
total_synthetic_samples: 78
qc_pass: 64
qc_fail: 14
```

科研定位：

```text
copy-paste 是可解释 baseline，但空间约束和融合质量有限。
它可以作为后续 diffusion model 的对照方法。
```

注意：

```text
不要把 copy-paste 写成高质量生成方法。
它更适合用来证明传统/规则方法在真实病灶融合方面存在局限。
```

### Step 8：3D VAE

状态：已完成正式训练与评估。

主要结果：

```text
epochs: 500
best_epoch: 304
best_val_loss: 0.032061
mae_mean: 0.044136
ssim3d_global_mean: 0.978309
foreground_dice_mean: 0.990567
```

科研定位：

```text
提供 MRI -> latent -> MRI 的压缩空间。
Step 9 和 Step 10 都复用这个 frozen VAE，不重新训练 VAE。
```

### Step 9：Unconditional Latent Diffusion

状态：baseline 已完成，有 checkpoint 和采样结果。

主要产物：

```text
code/step_9_latent_diffusion/outputs/best.pt
code/step_9_latent_diffusion/samples/uncond_ldm_bs8_mc64_best/
```

科研定位：

```text
证明 latent diffusion 能够生成新生儿脑 MRI 样本，
但无条件模型不能控制 lesion 的位置、范围和病灶模式。
```

注意：

```text
当前 Windows 工程中的 Step 9 training_history 不完整，
但 checkpoint 和采样结果已经存在。
论文中应避免过度依赖 Step 9 训练曲线。
```

### Step 10：Lesion-Conditioned Latent Diffusion

状态：已完成正式 1000 epoch 长训、best checkpoint、采样和初步评估。

Step 10 训练的模型：

```text
Lesion-conditioned latent diffusion U-Net
```

输入：

```text
noisy latent z_t
timestep t
lesion mask condition
```

输出：

```text
predicted noise
```

训练目标：

```text
MSE(predicted_noise, true_noise)
```

重要说明：

```text
Step 10 只训练 diffusion U-Net，不重新训练 VAE。
VAE 使用 Step 8 的 frozen VAE。
```

#### Step 10 数据集

状态：已完成。

数据：

```text
num_cases: 78
latent_shape: 8 x 16 x 16 x 16
condition_shape: 1 x 16 x 16 x 16
```

服务器版数据：

```text
code/step_10_lesion_conditioned_latent_diffusion/lesion_conditioned_dataset_server/lesion_conditioned_latents.pt
```

注意：

```text
BONBID-HIE metadata 中有 82 例，
但 Step 9/10 latent dataset 使用 78 例。
缺少的 subject: 001, 002, 302, 436。
当前论文/报告中应统一口径为 Step 9/10 使用 78 例。
```

#### Step 10 正式训练

状态：已完成。

训练目录：

```text
code/step_10_lesion_conditioned_latent_diffusion/outputs/lesion_cond_ldm_1000ep_bs8_mc64_20260622_224951
```

关键结果：

```text
epochs: 1000
train cases: 66
val cases: 12
best epoch: 576
best val_noise_mse: 0.018869
best checkpoint:
code/step_10_lesion_conditioned_latent_diffusion/outputs/lesion_cond_ldm_1000ep_bs8_mc64_20260622_224951/checkpoints/best.pt
```

训练趋势：

```text
前 100 epoch:
train_mean = 0.236502
val_mean   = 0.222877

最后 100 epoch:
train_mean = 0.047954
val_mean   = 0.513860
```

解释：

```text
训练集 loss 明显下降，说明模型学到了训练分布。
验证集后期波动和上升，说明 600 epoch 后存在过拟合趋势。
因此后续采样和评估应使用 best.pt，而不是最后一轮。
```

#### Step 10 采样

状态：已完成多组采样。

已完成采样目录：

```text
code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/lesion_cond_1000ep_best_samples_20260623_174508

code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/lesion_cond_idx0_repeat8_20260623_174922

code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/repeat_condition_003_subject028_small_lesion_20260623_175229

code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/zero_condition_control_20260623_175426
```

采样检查结果：

```text
生成 MRI 均为非空 128 x 128 x 128 体数据。
强度范围约为 [-1, 1]。
condition index 0: subject 010，大病灶条件。
condition index 3: subject 028，小病灶条件。
zero condition: 无 lesion condition 对照。
```

已生成可视化：

```text
code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/step10_repeat_zero_comparison_montage.png

code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/lesion_cond_idx0_repeat8_20260623_174922/repeat8_montage.png

code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/repeat_condition_003_subject028_small_lesion_20260623_175229/repeat8_montage.png

code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/zero_condition_control_20260623_175426/repeat8_montage.png
```

#### Step 10 condition-vs-zero 评估

状态：已完成初步定量评估。

评估脚本：

```text
code/step_10_lesion_conditioned_latent_diffusion/evaluate_condition_effect.py
```

评估结果目录：

```text
code/step_10_lesion_conditioned_latent_diffusion/outputs/evaluation/condition_vs_zero_20260623_180312
```

主要结果：

```text
idx0 / subject010 大病灶:
conditioned mask_minus_nonmask mean = 0.789447
zero mask_minus_nonmask mean        = 0.944824
delta = -0.155377

idx3 / subject028 小病灶:
conditioned mask_minus_nonmask mean = 0.968631
zero mask_minus_nonmask mean        = 0.952611
delta = +0.016021
```

解释：

```text
Step 10 条件采样流程成立，conditioned 和 zero 可以进行定量比较。
小病灶 condition 有轻微正向 mask-region contrast 增强。
大病灶 condition 没有优于 zero，说明当前 Step 10 还不能宣称“稳定精准病灶可控”。
当前结果更适合表述为：
lesion condition 已经进入生成流程并产生可测量影响，但仍需要 anatomy condition / lesion-aware attention 进一步增强。
```

## 4. 当前不能声称已经完成的内容

以下内容尚未完成，不应写成已有成果：

```text
1. anatomy-conditioned diffusion 尚未完成。
2. lesion-aware attention 尚未完成。
3. counterfactual pair generation 尚未完成。
4. 下游 segmentation / classification 验证尚未完成。
5. clinical utility / Real + Synthetic 下游提升尚未完成。
```

尤其不要写：

```text
我们已经完成 anatomy + lesion + attention + counterfactual 的完整模型。
```

更准确的当前表述是：

```text
我们已经完成 lesion-conditioned latent diffusion 的训练、采样和初步可控性评估。
结果显示 lesion condition 可以进入生成流程并产生一定影响，
但病灶可控性仍不稳定，下一步需要加入 anatomy condition 和 lesion-aware attention。
```

## 5. 下一步应该做什么

### Step 11：加入 weak anatomy condition

下一步建议不要直接上完整 tissue map，而是先加入更稳的弱解剖条件：

```text
lesion mask + brain mask / foreground mask condition
```

原因：

```text
1. 当前 Step 10 只有 lesion mask，脑结构稳定性和病灶区域响应仍不够强。
2. 完整 tissue map 质量和跨数据集一致性尚未完全确认。
3. brain mask / foreground mask 更容易从现有 MRI 或 lesion/preprocess 结果中获得。
4. weak anatomy condition 可以先约束脑轮廓和前景区域，降低生成漂移。
```

Step 11 的目标：

```text
训练 anatomy + lesion conditioned latent diffusion。
输入为 z_t + lesion_condition + brain/foreground_condition。
验证 anatomy condition 是否提升脑结构稳定性和 mask-region 响应。
```

### Step 11 推荐实验设计

建议新增实验：

```text
Exp 3: Step 9 unconditional latent diffusion
Exp 4: Step 10 lesion-conditioned latent diffusion
Exp 5: Step 11 lesion + foreground/brain-mask conditioned latent diffusion
```

比较重点：

```text
1. brain shape stability
2. foreground consistency
3. lesion mask-region contrast
4. zero-condition vs lesion-condition difference
5. repeated sampling diversity
```

### Step 11 需要实现的内容

建议按下面顺序做：

```text
1. 构建 anatomy condition dataset：
   从 MRI 非零区域或预处理前景得到 brain/foreground mask。

2. 将 foreground mask 下采样到 latent resolution：
   1 x 16 x 16 x 16。

3. 拼接条件：
   z_t + lesion_condition + foreground_condition。

4. 修改 U-Net 输入通道：
   latent_channels 8 + condition_channels 2。

5. 训练 Step 11：
   lesion + foreground conditioned latent diffusion。

6. 采样对照：
   lesion only vs lesion + foreground vs zero condition。

7. 定量评估：
   foreground consistency、mask-region contrast、non-mask stability。
```

## 6. 当前论文/报告叙事建议

当前可以写成：

```text
首先建立传统增强和 copy-paste baseline，证明简单增强方法在病灶空间控制与真实融合方面存在不足。
随后训练 3D VAE，并在 latent space 中建立 unconditional diffusion baseline。
在此基础上，引入 lesion mask condition，完成 lesion-conditioned latent diffusion 的正式训练与采样评估。
初步结果表明，lesion condition 能够进入生成流程并对病灶区域统计产生影响，
但其控制效果仍不稳定，因此下一阶段将引入 weak anatomy condition 和 lesion-aware attention。
```

不建议写成：

```text
当前模型已经可以稳定、精确地按 lesion mask 生成病灶。
```

更严谨的写法：

```text
当前模型完成了从 unconditional generation 到 lesion-conditioned generation 的关键过渡。
Step 10 结果验证了病灶条件控制的可行性，但也暴露了单独 lesion mask 条件不足的问题。
这为 Step 11 的 anatomy + lesion condition 设计提供了明确依据。
```

## 7. 当前最重要的下一条行动

```text
实现 Step 11：lesion mask + foreground / brain mask conditioned latent diffusion。
```

短期目标：

```text
先做 foreground mask condition，不急着做完整 tissue map。
```

完成 Step 11 后，再考虑：

```text
Step 12: lesion-aware attention
Step 13: counterfactual pair generation
Step 14: downstream segmentation / classification validation
```

---

## 2026-06-23 Update: Step 11 training completed

### Current status

Step 11 has now moved from "to do" to "formal training completed".

Current completed stage:

```text
Step 11: lesion + weak anatomy / foreground conditioned latent diffusion
```

The Step 11 model uses the frozen Step 8 VAE and trains only the latent diffusion U-Net.

Input:

```text
noisy latent z_t
timestep t
lesion mask condition
foreground / weak brain mask condition
```

Condition tensor:

```text
condition_shape: 2 x 16 x 16 x 16
channel 0: lesion
channel 1: foreground
```

Output:

```text
predicted noise
```

Training objective:

```text
MSE(predicted_noise, true_noise)
```

### Step 11 dataset

Dataset path:

```text
code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt
```

Dataset summary:

```text
num_cases: 78
latent_shape: 8 x 16 x 16 x 16
condition_shape: 2 x 16 x 16 x 16
condition_channel_names: lesion, foreground
lesion_condition_mean: 0.020840
foreground_condition_mean: 0.839932
```

### Step 11 formal training

Training directory:

```text
code/step_11_anatomy_conditioned_latent_diffusion/outputs/anatomy_cond_ldm_1000ep_bs8_mc64_20260623_182726
```

Key result:

```text
epochs: 1000
train cases: 66
val cases: 12
best epoch: 234
best val_noise_mse: 0.029125
best train_noise_mse: 0.095175
best checkpoint:
code/step_11_anatomy_conditioned_latent_diffusion/outputs/anatomy_cond_ldm_1000ep_bs8_mc64_20260623_182726/checkpoints/best.pt
```

Training trend:

```text
first 100 epochs:
train_mean = 0.240485
val_mean   = 0.240333

last 100 epochs:
train_mean = 0.047626
val_mean   = 0.533398
```

Interpretation:

```text
The Step 11 training run completed successfully: the full 1000 epochs finished, best.pt exists, and the dataset / condition tensor shapes are correct.
However, the validation loss rises strongly in the later epochs while training loss continues to decrease.
This indicates late-stage overfitting.
Therefore, all Step 11 sampling and evaluation should use best.pt from epoch 234, not the final epoch.
```

### Step 11 validation script

New validation script:

```text
code/step_11_anatomy_conditioned_latent_diffusion/validate_step11_training.py
```

Shell wrapper:

```text
code/step_11_anatomy_conditioned_latent_diffusion/run_validate_step11_training.sh
```

Purpose:

```text
Validate whether Step 11 formal training completed correctly.
Check run_config.json, training_history.json, latent_normalization.pt, best.pt, dataset shape, condition channels, epoch count, and late-overfitting trend.
Generate JSON / CSV / Markdown validation reports.
```

Recommended command:

```bash
bash code/step_11_anatomy_conditioned_latent_diffusion/run_validate_step11_training.sh
```

### What can now be claimed

It is now reasonable to state:

```text
We have completed formal training of a lesion + weak-anatomy conditioned latent diffusion model.
The model incorporates both lesion masks and foreground / brain-mask-like weak anatomy conditions in latent space.
Training completed successfully, and the best validation checkpoint was obtained at epoch 234.
```

Do not yet claim:

```text
The Step 11 model has been proven to improve lesion controllability or brain-shape stability.
```

Reason:

```text
Step 11 sampling, condition-vs-zero comparison, foreground consistency evaluation, and visual QC have not yet been completed.
Training success is established, but generative-control improvement still requires sampling and evaluation.
```

### Next action

The next stage should be:

```text
Step 11 sampling and evaluation:
1. sample lesion + foreground conditioned outputs using epoch-234 best.pt
2. generate matched zero-condition controls
3. compare Step 10 lesion-only vs Step 11 lesion+foreground
4. quantify foreground consistency, mask-region contrast, non-mask stability, and repeated-sampling diversity
```

---

## 2026-06-23 Update: Step 11 QC completed and Step 12 planned

### Step 11 sampling / QC status

Step 11 sampling has been completed for:

```text
step11_full_best_first8
step11_idx0_repeat8_full
step11_idx3_repeat8_full
step11_zero_repeat8
```

Generated outputs:

```text
32 generated MRI volumes
shape: 128 x 128 x 128
all finite, non-empty .nii.gz files
```

Visual QC:

```text
code/step_11_anatomy_conditioned_latent_diffusion/samples/qc_summary/step11_three_view_overlay_montage.png
```

Step10-vs-Step11 quantitative comparison:

```text
code/step_11_anatomy_conditioned_latent_diffusion/outputs/evaluation/step10_vs_step11_idx0/
code/step_11_anatomy_conditioned_latent_diffusion/outputs/evaluation/step10_vs_step11_idx3/
```

### Step 11 interpretation

Current Step 11 result:

```text
Training: successful
Sampling: successful
Numerical validity: successful
Generation quality: not yet satisfactory
```

Main observation:

```text
Step 11 reduces some non-lesion/global variation, suggesting a smoother or more constrained generation.
However, lesion-region contrast becomes much weaker than Step 10.
Visual QC still shows unstable brain morphology, block artifacts, and checkerboard/stripe artifacts.
```

Key comparison:

```text
idx0:
Step10 lesion contrast = 0.789447
Step11 lesion contrast = 0.093932
delta = -0.695515

idx3:
Step10 lesion contrast = 0.968631
Step11 lesion contrast = 0.301704
delta = -0.666927
```

Conclusion:

```text
Do not claim Step 11 is better than Step 10.
Step 11 should be described as a weak-anatomy conditioning experiment that improved some stability proxies but weakened lesion response.
```

### Why not continue blind Step 11 training?

Step 11's problem is not only under-training.

Evidence:

```text
Step 11 trained for 1000 epochs.
Best validation epoch was 234.
Later epochs showed overfitting.
Sampling from best.pt still showed weak lesion response.
```

Interpretation:

```text
The broad foreground condition likely dominates the small lesion condition.
Simple input concatenation is not enough to preserve lesion-specific control.
```

### Step 12: lesion-aware conditioned latent diffusion

New code:

```text
code/step_12_lesion_aware_latent_diffusion/train_lesion_aware_latent_diffusion.py
code/step_12_lesion_aware_latent_diffusion/sample_lesion_aware_latent_diffusion.py
code/step_12_lesion_aware_latent_diffusion/run_train_lesion_aware_ldm.sh
code/step_12_lesion_aware_latent_diffusion/run_sample_lesion_aware_ldm.sh
```

Step 12 method change:

```text
1. Multi-scale condition encoder instead of input-only concatenation.
2. Lesion condition channel is up-weighted before condition encoding.
3. Foreground channel is down-weighted before condition encoding.
4. Diffusion noise-prediction loss is lesion-weighted.
```

Step 12 goal:

```text
Recover lesion-region response while preserving the stabilizing effect of weak foreground anatomy condition.
```

Recommended first formal run:

```bash
EPOCHS=600 BATCH_SIZE=8 MODEL_CHANNELS=64 TIMESTEPS=1000 LEARNING_RATE=2e-4 DEVICE=cuda \
RUN_NAME=lesion_aware_ldm_600ep_bs8_mc64 \
bash code/step_12_lesion_aware_latent_diffusion/run_train_lesion_aware_ldm.sh
```

### Conditions for entering the next training phase

Do not enter another training phase merely because the current run finished.

The minimum conditions are:

```text
1. Current-stage training completed and best.pt exists.
2. Sampling completed for idx0, idx3, and zero-condition controls.
3. Three-view QC montage generated with lesion/foreground overlays.
4. Step12 lesion-region contrast is not worse than Step10 on idx0 and idx3.
5. Step12 foreground consistency is not worse than Step11.
6. Non-mask stability does not collapse.
7. Repeated sampling diversity remains nonzero.
8. Visual QC shows fewer block/checkerboard artifacts than Step11.
```

Decision rule:

```text
If Step12 improves lesion contrast but artifacts remain:
  improve decoder/sampling/QC or reduce artifact sources.

If Step12 still fails to improve lesion contrast:
  do not continue longer training.
  move to explicit lesion-aware attention or cross-attention.

If Step12 improves lesion contrast and foreground stability:
  proceed to counterfactual pair generation and downstream validation.
```

---

## 2026-06-24 Update: Step 12 training completed

### Step 12 formal training status

Step 12 lesion-aware conditioned latent diffusion has completed formal training.

Training run:

```text
code/step_12_lesion_aware_latent_diffusion/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142
```

Configuration:

```text
epochs: 600
batch_size: 8
model_channels: 64
timesteps: 1000
learning_rate: 2e-4
condition_shape: 2 x 16 x 16 x 16
conditioning: multi_scale_condition_encoder_plus_lesion_weighted_loss
lesion_condition_scale: 2.0
foreground_condition_scale: 0.5
lesion_loss_weight: 3.0
foreground_loss_weight: 0.25
```

Training result:

```text
epoch_count: 600
best_epoch: 219
best_val_weighted_noise_mse: 0.040805
best_train_weighted_noise_mse: 0.089299
last_epoch: 600
last_val_weighted_noise_mse: 0.361513
last_train_weighted_noise_mse: 0.125497
```

Training trend:

```text
first 100 epochs:
train_mean = 0.248857
val_mean   = 0.243429

last 100 epochs:
train_mean = 0.068226
val_mean   = 0.429432
```

Interpretation:

```text
Step 12 training completed successfully and best.pt exists.
The later validation loss is higher than the early validation loss while train loss decreases, so there is late-stage overfitting / validation instability.
All Step 12 sampling and evaluation should use best.pt from epoch 219, not the final epoch.
```

Best checkpoint:

```text
code/step_12_lesion_aware_latent_diffusion/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt
```

### Step 12 validation and comparison scripts

New validation script:

```text
code/step_12_lesion_aware_latent_diffusion/validate_step12_training.py
code/step_12_lesion_aware_latent_diffusion/run_validate_step12_training.sh
```

New comparison script:

```text
code/step_12_lesion_aware_latent_diffusion/compare_step10_step11_step12_samples.py
code/step_12_lesion_aware_latent_diffusion/run_compare_step10_step11_step12_idx0.sh
code/step_12_lesion_aware_latent_diffusion/run_compare_step10_step11_step12_idx3.sh
```

Recommended next commands:

```bash
bash code/step_12_lesion_aware_latent_diffusion/run_validate_step12_training.sh
```

Then sample Step 12 using best.pt:

```bash
DIFFUSION_CHECKPOINT=code/step_12_lesion_aware_latent_diffusion/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt \
VAE_CHECKPOINT=code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt \
CONDITION_INDICES=0 \
NUM_SAMPLES=8 \
SAMPLE_NAME=step12_idx0_repeat8_full \
bash code/step_12_lesion_aware_latent_diffusion/run_sample_lesion_aware_ldm.sh

DIFFUSION_CHECKPOINT=code/step_12_lesion_aware_latent_diffusion/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt \
VAE_CHECKPOINT=code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt \
CONDITION_INDICES=3 \
NUM_SAMPLES=8 \
SAMPLE_NAME=step12_idx3_repeat8_full \
bash code/step_12_lesion_aware_latent_diffusion/run_sample_lesion_aware_ldm.sh

DIFFUSION_CHECKPOINT=code/step_12_lesion_aware_latent_diffusion/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt \
VAE_CHECKPOINT=code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt \
ZERO_CONDITION=1 \
NUM_SAMPLES=8 \
SAMPLE_NAME=step12_zero_repeat8 \
bash code/step_12_lesion_aware_latent_diffusion/run_sample_lesion_aware_ldm.sh
```

After Step 12 samples are generated:

```bash
STEP12_DIR=code/step_12_lesion_aware_latent_diffusion/samples/<actual_step12_idx0_sample_dir> \
bash code/step_12_lesion_aware_latent_diffusion/run_compare_step10_step11_step12_idx0.sh

STEP12_DIR=code/step_12_lesion_aware_latent_diffusion/samples/<actual_step12_idx3_sample_dir> \
bash code/step_12_lesion_aware_latent_diffusion/run_compare_step10_step11_step12_idx3.sh
```

### Current decision status

Current Step 12 status:

```text
Training success: yes
Sampling success: pending
Visual QC: pending
Step10/Step11/Step12 comparison: pending
```

Do not claim Step 12 improves Step 11 until Step 12 sampling and three-stage comparison are completed.

### Step 12 sampling and three-stage comparison completed

Step 12 sampling has now been completed for:

```text
idx0 repeat8
idx3 repeat8
zero-condition repeat8
```

Three-stage comparison reports:

```text
code/step_12_lesion_aware_latent_diffusion/evaluation/step10_step11_step12_idx0/20260624_163926
code/step_12_lesion_aware_latent_diffusion/evaluation/step10_step11_step12_idx3/20260624_164221
```

#### idx0 result

```text
Step10 lesion contrast: 0.789447
Step11 lesion contrast: 0.093932
Step12 lesion contrast: 0.677477

Step12 - Step11 lesion contrast: +0.583545
Step12 - Step10 lesion contrast: -0.111970

Step10 foreground dice proxy: 0.947367
Step11 foreground dice proxy: 0.899577
Step12 foreground dice proxy: 0.922907

Step10 voxelwise_std_global: 0.129409
Step11 voxelwise_std_global: 0.075118
Step12 voxelwise_std_global: 0.070884
```

#### idx3 result

```text
Step10 lesion contrast: 0.968631
Step11 lesion contrast: 0.301704
Step12 lesion contrast: 0.760428

Step12 - Step11 lesion contrast: +0.458724
Step12 - Step10 lesion contrast: -0.208203

Step10 foreground dice proxy: 0.947367
Step11 foreground dice proxy: 0.899637
Step12 foreground dice proxy: 0.919220

Step10 voxelwise_std_global: 0.113805
Step11 voxelwise_std_global: 0.109649
Step12 voxelwise_std_global: 0.057181
```

#### Interpretation

Current Step 12 result:

```text
Step12 substantially improves lesion-region response compared with Step11.
Step12 does not yet surpass Step10 lesion contrast.
Step12 foreground consistency is better than Step11 but still below Step10.
Step12 repeated-sampling voxelwise diversity is lower than both Step10 and Step11, suggesting stronger stability but possible diversity shrinkage.
```

Recommended scientific wording:

```text
The lesion-aware Step12 design partially recovers the lesion response that was weakened by Step11 weak-anatomy conditioning.
Compared with Step11, Step12 improves lesion-region contrast for both large-lesion and small-lesion conditions, while also improving foreground consistency.
However, Step12 still does not exceed the Step10 lesion-only model in lesion contrast, and its lower repeated-sampling diversity suggests a possible stability-diversity trade-off.
```

Do not claim:

```text
Step12 is the final best controllable lesion synthesis model.
```

More accurate claim:

```text
Step12 is a successful lesion-aware correction of Step11, but further work is needed to match or exceed Step10 lesion contrast while preserving anatomy stability and sample diversity.
```

### Step 12 visual QC completed

Step 12 three-view QC montage:

```text
code/step_12_lesion_aware_latent_diffusion/samples/qc_summary/step11_three_view_overlay_montage.png
```

Step 12 sampling numeric QC:

```text
code/step_12_lesion_aware_latent_diffusion/samples/qc_summary/step12_sampling_qc_summary.json
```

Visual QC observation:

```text
Step12 generated samples show more continuous brain-like morphology than Step11.
The severe block/checkerboard artifacts seen in Step11 are reduced.
idx0 and idx3 repeated samples are visually stable.
zero-condition samples can still generate complete brain-like volumes, which means the model has learned a strong unconditional/anatomical prior.
```

Important caution:

```text
Step12 repeated samples are visually very similar.
This supports improved stability but also suggests reduced diversity / possible sample contraction.
Zero-condition samples are not empty and still contain plausible brain-like structure, so condition controllability must be interpreted through relative lesion-region response rather than simple presence/absence of a brain.
```

Current decision:

```text
Step12 is worth keeping as the current best anatomy-stable branch.
It improves Step11 visually and quantitatively, especially lesion response.
However, it still does not surpass Step10 lesion contrast and may reduce diversity.
```

Recommended next stage:

```text
Step 13 should not yet be full downstream validation.
The next scientific step should be controlled counterfactual sampling:
  same foreground/anatomy condition
  different lesion masks
  compare whether lesion-region statistics change while non-lesion foreground remains stable

This directly tests controllability and addresses the main remaining question:
does Step12 respond specifically to lesion condition rather than only generating stable anatomy?
```

---

## 2026-06-24 Update: Current objective after Step 12

### Current objective

The current objective is no longer additional blind training.

The current objective is:

```text
Step 13: controlled counterfactual sampling
```

Core scientific question:

```text
Does Step12 truly respond to lesion-mask condition,
or does it mainly generate stable neonatal brain anatomy regardless of lesion condition?
```

This question is important because Step 12 has shown:

```text
1. training success
2. sampling success
3. better visual stability than Step11
4. stronger lesion response than Step11
5. lesion contrast still below Step10
6. lower repeated-sampling diversity
7. zero-condition samples can still generate complete brain-like volumes
```

Therefore, the next goal is to prove or disprove condition-specific controllability.

### Step 13 design

Step 13 should use counterfactual condition pairs.

Main experiment:

```text
same foreground / anatomy condition
different lesion masks
```

Expected test:

```text
If the model is truly lesion-controllable,
changing only the lesion mask should mainly change generated appearance inside the lesion region,
while non-lesion foreground anatomy remains relatively stable.
```

Control experiment:

```text
same lesion mask
different foreground / anatomy conditions
```

Expected test:

```text
If foreground condition is meaningful,
changing foreground while keeping lesion fixed should affect global brain structure more than lesion-local contrast.
```

### Step 13 expected outputs

Step 13 should produce:

```text
1. counterfactual condition pairs
2. same-foreground / different-lesion generated samples
3. same-lesion / different-foreground generated samples
4. counterfactual montage
5. lesion-region change metric
6. non-lesion foreground stability metric
7. counterfactual evaluation report
```

### Decision after Step 13

If Step 13 shows lesion-specific changes:

```text
Proceed toward downstream segmentation / classification validation.
The model can be described as having measurable lesion-condition controllability.
```

If Step 13 does not show lesion-specific changes:

```text
Do not proceed to downstream validation yet.
The next model improvement should be explicit lesion-aware attention or cross-attention.
```

If Step 13 shows lesion-specific changes but low diversity:

```text
Keep Step12 as the anatomy-stable branch,
but add diversity-preserving sampling or condition perturbation before downstream validation.
```

### Current one-sentence summary

```text
The project has completed lesion-aware anatomy-conditioned latent diffusion training and evaluation through Step12;
the immediate next objective is controlled counterfactual sampling to verify whether lesion masks causally and specifically control generated lesion-region appearance.
```

---

## 2026-06-24 Update: Step 13 controlled counterfactual sampling implemented

### Step 13 implementation status

Step 13 has now been implemented as an explicit controlled counterfactual sampling module:

```text
code/step_13_counterfactual_sampling/
```

Main scripts:

```text
sample_counterfactual_step12.py
evaluate_counterfactual_pairs.py
visualize_counterfactual_pairs.py
run_step13_counterfactual_sampling.sh
run_step13_counterfactual_sampling.ps1
```

Step 13 does not train a new model. It reuses the Step 12 best checkpoint and tests whether the trained model responds specifically to lesion-mask changes.

Core design:

```text
same foreground / weak-anatomy condition
different lesion masks
paired initial diffusion noise
paired reverse-step stochastic noise
```

This is stricter than ordinary repeated sampling because paired samples share stochasticity within each counterfactual group. Therefore, paired differences are more attributable to the changed condition channel rather than random sampling noise.

### Step 13 formal run completed

Formal run:

```text
code/step_13_counterfactual_sampling/samples/step13_counterfactual_20260624_211116
code/step_13_counterfactual_sampling/evaluation/step13_counterfactual_20260624_211116
code/step_13_counterfactual_sampling/figures/step13_counterfactual_20260624_211116/counterfactual_montage.png
```

Formal run metrics:

```text
pairwise_comparisons: 24
comparison_type: same_foreground_different_lesion

lesion_union_abs_change: 0.290604
nonlesion_foreground_abs_change: 0.110952
localization_ratio: 2.649052
lesion_focus_fraction: 0.134988
lesion_union_fraction_of_foreground: 0.054320

lesion_change_exceeds_nonlesion_change: True
focus_exceeds_volume_fraction: True
```

Interpretation:

```text
Under the same foreground/anatomy condition and paired sampling noise, changing the lesion condition produces stronger changes inside the lesion-union region than in the non-lesion foreground region.
This supports measurable lesion-condition responsiveness of the Step 12 model.
```

Important caution:

```text
The counterfactual montage also shows residual brain-boundary / global intensity differences.
Therefore, Step 13 should not be described as perfectly localized lesion control.
The correct wording is measurable synthetic counterfactual lesion-condition responsiveness, not real causal evidence.
```

### Step 13 stricter evaluation upgrade

After inspecting the formal montage, Step 13 was made stricter.

New control group:

```text
same lesion condition
different foreground / weak-anatomy conditions
```

Purpose:

```text
Test whether foreground conditioning produces broader anatomical effects than lesion conditioning.
```

New metric decomposition:

```text
lesion-union region
non-lesion foreground interior
non-lesion foreground boundary band
```

Reason:

```text
Visual difference maps can be dominated by brain-edge changes.
Separating foreground boundary from foreground interior prevents over-claiming lesion localization.
```

New metrics:

```text
nonlesion_interior_abs_change
nonlesion_boundary_abs_change
interior_localization_ratio
boundary_to_interior_ratio
lesion_vs_interior_change_fraction
boundary_change_is_present
```

Strict smoke test:

```text
code/step_13_counterfactual_sampling/samples/step13_strict_smoke_20260624_212131
code/step_13_counterfactual_sampling/evaluation/step13_strict_smoke_20260624_212131
code/step_13_counterfactual_sampling/figures/step13_strict_smoke_20260624_212131/counterfactual_montage.png
```

Strict formal run:

```text
code/step_13_counterfactual_sampling/samples/step13_counterfactual_20260624_212733
code/step_13_counterfactual_sampling/evaluation/step13_counterfactual_20260624_212733
code/step_13_counterfactual_sampling/figures/step13_counterfactual_20260624_212733/counterfactual_montage.png
```

Strict smoke primary result:

```text
same_foreground_different_lesion count: 6
lesion_union_abs_change: 0.289643
nonlesion_foreground_abs_change: 0.111165
nonlesion_interior_abs_change: 0.105448
nonlesion_boundary_abs_change: 0.123766
localization_ratio: 2.593363
interior_localization_ratio: 2.977573
boundary_to_interior_ratio: 1.350841
lesion_focus_fraction: 0.131131
lesion_union_fraction_of_foreground: 0.054320

lesion_change_exceeds_nonlesion_change: True
lesion_change_exceeds_nonlesion_interior_change: True
focus_exceeds_volume_fraction: True
boundary_change_is_present: True
```

Strict smoke control result:

```text
same_lesion_different_foreground count: 2
lesion_union_abs_change: 0.000764
nonlesion_foreground_abs_change: 0.000405
nonlesion_interior_abs_change: 0.000278
nonlesion_boundary_abs_change: 0.000609
```

Strict formal primary result:

```text
pairwise_comparisons: 32

same_foreground_different_lesion count: 24
lesion_union_abs_change: 0.298490
nonlesion_foreground_abs_change: 0.110289
nonlesion_interior_abs_change: 0.105524
nonlesion_boundary_abs_change: 0.120922
localization_ratio: 2.732578
interior_localization_ratio: 3.225733
boundary_to_interior_ratio: 1.427251
lesion_focus_fraction: 0.138666
lesion_vs_interior_change_fraction: 0.209378
lesion_union_fraction_of_foreground: 0.054320

lesion_change_exceeds_nonlesion_change: True
lesion_change_exceeds_nonlesion_interior_change: True
focus_exceeds_volume_fraction: True
boundary_change_is_present: True
```

Strict formal foreground-swap control:

```text
same_lesion_different_foreground count: 8
lesion_union_abs_change: 0.000910
nonlesion_foreground_abs_change: 0.000425
nonlesion_interior_abs_change: 0.000300
nonlesion_boundary_abs_change: 0.000625
```

Interpretation of stricter smoke test:

```text
The lesion-swap experiment remains positive after separating non-lesion foreground interior and boundary.
The lesion-union change is approximately 2.98 times the non-lesion foreground interior change.
However, boundary_change_is_present is also true, so visual differences are not perfectly localized.

The foreground-swap control shows very small absolute changes, suggesting that the current Step 12 model is much more responsive to lesion-channel changes than to foreground-channel swaps for the tested indices.
This supports lesion-condition responsiveness, but also suggests that weak foreground conditioning may act more as a stabilizing prior than as a strong anatomy-control handle.
```

Updated interpretation after strict formal run:

```text
The strict formal run confirms the smoke-test trend.
When foreground/anatomy is fixed and lesion condition is changed, lesion-union change is approximately 2.73 times the non-lesion foreground change and approximately 3.23 times the non-lesion foreground interior change.
The lesion focus fraction is also higher than the lesion-union volume fraction, supporting lesion-specific responsiveness.

However, boundary_to_interior_ratio is 1.43 and boundary_change_is_present is true.
Therefore, visual differences include residual brain-boundary effects.
The result should be described as measurable but imperfect lesion-condition controllability.
```

Updated recommended server command for stricter Step 13:

```bash
CONDA_ENV=base \
DIFFUSION_CHECKPOINT=code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt \
VAE_CHECKPOINT=code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt \
FOREGROUND_INDICES=0,3 \
LESION_INDICES=0,3 \
NUM_REPEATS=4 \
INCLUDE_FOREGROUND_SWAP_CONTROL=1 \
SEED=20260624 \
DEVICE=cuda \
bash code/step_13_counterfactual_sampling/run_step13_counterfactual_sampling.sh
```

Current Step 13 conclusion:

```text
Step 13 provides useful evidence that Step 12 has measurable lesion-condition responsiveness under controlled paired sampling.
The evidence is stronger after adding paired stochasticity, foreground-swap controls, and boundary-aware metrics.
Nevertheless, controllability remains imperfect because visual differences include residual boundary/global changes.
Step 12 + Step 13 can be treated as the current best candidate method, but not as a fully precise clinical-grade controllable generator.
```

---

## 2026-06-24 中文总结：当前方法定位与高质量 MRI 生成路线

### 一、当前方法是否准确

当前项目的方法路线在科学上是成立的，但它目前更适合支撑：

```text
病灶条件可控生成 / lesion-controllable MRI generation
```

而不是直接声称已经实现：

```text
高保真、临床级、完全真实的 MRI 图像生成
```

当前 Step 8 到 Step 13 的主线是：

```text
3D VAE
-> latent diffusion
-> lesion / foreground condition
-> lesion-aware conditioning
-> controlled counterfactual sampling
```

这个路线的优点是：

```text
1. 与 BONBID-HIE 数据集高度匹配，因为 BONBID-HIE 有真实 lesion mask。
2. Step 10 到 Step 13 已经证明 lesion condition 可以进入生成流程并产生可测响应。
3. Step 13 的 paired counterfactual sampling 证明 Step 12 对 lesion condition 有 measurable responsiveness。
4. 整体叙事完整：baseline -> VAE -> diffusion -> lesion-aware model -> counterfactual controllability。
```

但是如果研究目标是生成非常高质量的 MRI 图像，当前路线仍有不足：

```text
1. 训练病例太少，Step 9 到 Step 13 实际主要使用约 78 例 BONBID-HIE。
2. 当前 VAE latent 压缩较强：128 x 128 x 128 -> 8 x 16 x 16 x 16，细节和纹理容易丢失。
3. 当前 VAE 主要依赖 L1/KL 类重建目标，缺少 perceptual loss、adversarial loss 或高频细节约束。
4. Step 12 反复采样 diversity 偏低，说明模型更稳定，但可能存在 sample contraction。
5. foreground condition 目前较弱，Step 13 strict foreground-swap control 显示 foreground 改变几乎不影响生成结果。
6. Step 13 montage 中仍可见 brain-boundary / global residual difference，说明 lesion controllability 还不是完全局部精准。
```

因此，当前最准确的表述是：

```text
当前方法已经能够支持“可测的病灶条件响应”和“初步可控生成”。
但如果目标是高质量 MRI synthesis，还需要升级 autoencoder/decoder、增强 anatomy condition，并加入更强的图像质量约束。
```

### 二、与现有论文/参考方法的关系

当前目录中的参考方法大致分为三类：

```text
1. 高质量 3D brain MRI latent diffusion
   例如 essay5 的 Brain Imaging Generation with Latent Diffusion Models。
   这类方法依赖大规模数据，优势是高保真整体脑 MRI 生成。

2. 病灶/反事实/下游分割方法
   例如 essay2 的 DeepPWML。
   这类方法强调 lesion counterfactual map 和 segmentation，而不是单纯追求高保真 MRI 生成。

3. MRI 增强、标准化、超分辨率方法
   例如 SynthSR 和 LoHiResGAN。
   这类方法适合提高图像质量、标准化或超分辨率，但不是病灶可控生成的完整主模型。
```

与你当前目标最接近的方向是：

```text
semantic / anatomy / lesion label-to-image diffusion
```

也就是：

```text
tissue / anatomy label
+ lesion mask
+ lesion metadata
-> high-quality pathological MRI
```

这比当前只用：

```text
foreground mask + lesion mask
```

更适合生成高质量、结构合理、病灶可控的新生儿 HIE / brain injury MRI。

### 三、当前不建议继续做什么

短期内不建议继续盲目做：

```text
1. 继续加长 Step 12 训练 epoch。
2. 继续只调 lesion_condition_scale / foreground_condition_scale。
3. 在当前弱 foreground condition 下直接声称完整高质量主模型完成。
4. 直接把 FeTA / dHCP 混入主训练而不处理 domain gap。
```

原因：

```text
Step 12 已经有过拟合趋势，Step 13 已证明 lesion response 存在但不完美。
继续同一路线盲目训练，未必能解决图像细节、高频纹理、边界残差和 foreground condition 过弱的问题。
```

### 四、接下来清晰流程：从 1 开始
1. 固定当前结论，不再把 Step 12 说成最终模型
2. 做 Step 13b：多病例 controllability stress test
3. 做 Step 14A：诊断当前图像质量瓶颈
4. 做 Step 14B：升级高质量 autoencoder / decoder
5. 用新 decoder 重新解码 Step 12 / Step 13 latent
6. 做 Step 15：引入更强 anatomy / tissue condition
7. 做 Step 16：训练 anatomy + lesion label-conditioned diffusion
8. 做 Step 17：图像空间 refinement / super-resolution
9. 做 Step 18：下游 segmentation validation
10. 最终论文主线

#### 1. 固定当前结论，不再把 Step 12 说成最终模型

当前 Step 12 + Step 13 应被定位为：

```text
current best candidate model
当前最优候选模型
```

可以声称：

```text
模型具有可测的 lesion-condition responsiveness。
```

不能声称：

```text
模型已经能够生成临床级、高保真、完全局部精准可控的 MRI。
```

#### 2. 做 Step 13b：多病例 controllability stress test

目的：

```text
验证 Step 13 的 lesion-condition responsiveness 是否只在 idx0 / idx3 上成立，
还是对不同病灶大小、位置和模式都成立。
```

建议选择：

```text
small lesion
medium lesion
large lesion
focal lesion
multifocal lesion
diffuse lesion
left / right / bilateral lesion
```

输出：

```text
localization_ratio by lesion size
interior_localization_ratio by lesion pattern
failure cases
counterfactual montage for representative cases
```

判断：

```text
如果大多数病例 localization_ratio > 1 且 interior_localization_ratio > 1，
说明 lesion condition control 比较稳定。

如果只在大病灶有效，小病灶失败，
下一步需要加强 small-lesion attention 或 lesion-local loss。
```

#### 3. 做 Step 14A：诊断当前图像质量瓶颈

目的：

```text
判断图像质量问题主要来自 VAE decoder，还是来自 diffusion latent sampling。
```

需要比较三类图：

```text
真实 MRI
VAE reconstruction
Step 12 generated MRI
```

重点看：

```text
brain boundary sharpness
lesion region texture
ventricle / CSF contrast
global intensity realism
checkerboard / block artifacts
high-frequency detail
```

如果 VAE reconstruction 已经模糊：

```text
优先升级 autoencoder / decoder。
```

如果 VAE reconstruction 很好但 generated MRI 差：

```text
优先升级 diffusion model / sampling strategy。
```

#### 4. 做 Step 14B：升级高质量 autoencoder / decoder

当前 VAE 是项目里最关键的质量瓶颈之一。

建议建立：

```text
step_14_high_quality_autoencoder/
```

目标：

```text
训练更高质量的 3D AutoencoderKL 或 VQGAN-like autoencoder。
```

建议损失：

```text
L1 reconstruction loss
+ KL / VQ regularization
+ lesion-region weighted reconstruction loss
+ perceptual / feature loss
+ optional patch adversarial loss
```

重点指标：

```text
global MAE / SSIM
lesion MAE
lesion contrast preservation ratio
edge sharpness
high-frequency energy preservation
visual QC montage
```

目标不是只让 SSIM 高，而是：

```text
病灶区域、脑边界、脑室/CSF 对比和纹理细节更真实。
```

#### 5. 用新 decoder 重新解码 Step 12 / Step 13 latent

目的：

```text
判断图像质量是否可以仅通过更强 decoder 得到明显提升。
```

实验：

```text
old decoder output vs new decoder output
```

如果质量明显提升：

```text
说明主要瓶颈在 autoencoder。
```

如果提升不明显：

```text
说明 diffusion latent distribution 本身也需要升级。
```

#### 6. 做 Step 15：引入更强 anatomy / tissue condition

当前 foreground mask 太弱，不能充分控制脑结构。

下一阶段应从：

```text
foreground mask + lesion mask
```

升级为：

```text
pseudo tissue / anatomy map + lesion mask
```

可用条件包括：

```text
brain foreground
CSF / ventricle
white matter
gray matter
lesion mask
lesion size / volume
lesion pattern / severity
```

如果没有真实组织标签，可以使用 pseudo label：

```text
SynthSeg / SynthSR / 其他 neonatal segmentation 工具生成 pseudo tissue map
```

但论文中必须谨慎表述为：

```text
weak anatomy condition
pseudo anatomy label
```

不能写成真实人工 tissue label。

#### 7. 做 Step 16：训练 anatomy + lesion label-conditioned diffusion

目标模型应更接近：

```text
label-to-latent diffusion
```

输入：

```text
noise latent z_t
timestep t
pseudo anatomy / tissue condition
lesion mask condition
lesion metadata condition
```

输出：

```text
denoised MRI latent
```

目标：

```text
同时提高 brain structure realism、lesion controllability 和 image fidelity。
```

这一步才更接近“高质量 MRI 生成”的主模型。

#### 8. 做 Step 17：图像空间 refinement / super-resolution

如果 latent diffusion 输出整体结构合理，但纹理仍不够真实，可以增加：

```text
image-space refinement network
```

候选方式：

```text
2.5D U-Net refinement
3D residual refinement network
image-space diffusion refinement
super-resolution / denoising module
```

目标：

```text
减少模糊
减少 block artifacts
增强局部纹理
改善脑边界和 lesion 边界
```

这一步可以借鉴 SynthSR / LoHiResGAN 的思想，但不应把它们当成完整病灶生成主模型。

#### 9. 做 Step 18：下游 segmentation validation

当生成质量和可控性稳定后，再进入下游验证。

推荐任务：

```text
lesion segmentation
```

分组：

```text
Real only
Real + traditional augmentation
Real + copy-paste
Real + Step 12/13 synthetic
Real + high-quality upgraded synthetic
Synthetic only
```

指标：

```text
Dice
lesion recall / sensitivity
precision
HD95
small-lesion recall
large-lesion Dice
```

核心判断：

```text
Real + upgraded synthetic 是否优于 Real only。
Real + upgraded synthetic 是否优于 traditional augmentation / copy-paste。
```

#### 10. 最终论文主线

如果后续实验顺利，论文主线可以组织为：

```text
1. 新生儿 HIE / brain injury MRI 数据稀缺，病灶标注昂贵。
2. 传统增强和 copy-paste 难以生成真实、可控、多样的病灶 MRI。
3. BONBID-HIE 提供真实 lesion mask，可用于病灶先验建模和条件生成。
4. 先训练高质量 MRI latent autoencoder。
5. 再训练 anatomy + lesion conditioned latent diffusion。
6. 用 lesion-aware / boundary-aware 机制增强病灶局部响应。
7. 用 controlled counterfactual sampling 验证 lesion controllability。
8. 用真实下游 lesion segmentation 验证 synthetic MRI 的实际价值。
```

### 五、当前阶段最推荐的下一步

当前不要马上继续长训 Step 12。

最推荐的下一步是：

```text
Step 13b: 多病例 controllability stress test
Step 14A: 当前 VAE / diffusion 图像质量瓶颈诊断
Step 14B: 高质量 autoencoder / decoder 升级
```

优先级：

```text
1. 先做 Step 13b，确认可控性是否稳定。
2. 同时做 Step 14A，判断图像质量瓶颈来源。
3. 如果目标是高质量 MRI 生成，随后优先升级 autoencoder / decoder。
4. 再进入 anatomy / tissue label-conditioned diffusion。
5. 最后做 downstream segmentation validation。
```
## 2026-06-24 实时进展：ultra 后续实验工作区整理

### 一、为什么新建 `code/ultra`

当前 Step 12 / Step 13 已经证明模型具有可测量的 lesion-condition responsiveness，
但这还不是最终的高质量 MRI 生成主模型。为了避免后续实验分散在多个旧 step 文件夹中，
现在把剩余科研主线统一放到：

```text
code/ultra
```

这个目录作为后续正式实验工作区。旧的 Step 6 到 Step 13 保留为已有基础线，
新的严格测试、质量诊断、主模型升级和下游验证都放在 `ultra` 内部。

### 二、当前 `ultra` 文件结构

```text
code/ultra/
├── README.md
├── 13b_controllability_stress/
├── 14a_quality_diagnosis/
├── 14b_high_quality_autoencoder/
├── 15_anatomy_conditioning/
├── 16_label_conditioned_diffusion/
├── 17_image_refinement/
├── 18_downstream_validation/
├── shared/
└── archive/
```

每个后续步骤都已经有独立文件夹和 README，后续代码、输出、图像、评估结果都应该写入对应 step 文件夹。

### 三、后续清晰流程，从 1 开始

#### 1. Step 13b：多病例 controllability stress test

位置：

```text
code/ultra/13b_controllability_stress
```

目的：

```text
验证 Step 13 的 lesion-condition responsiveness 是否稳定存在，
而不是只在少数病例上成立。
```

测试维度：

```text
small / medium / large lesion
focal / multifocal / diffuse lesion
left / right / bilateral lesion
```

输出：

```text
selection/<run>/selected_cases.csv
samples/<run>/
evaluation/<run>/counterfactual_pair_metrics.csv
evaluation/<run>/ultra_stress_summary.json
evaluation/<run>/ultra_stress_report.md
figures/<run>/counterfactual_montage.png
```

判断：

```text
大多数 same_foreground_different_lesion 比较中：
localization_ratio > 1
interior_localization_ratio > 1
```

如果小病灶失败而大病灶成功，下一步需要加强 small-lesion attention 或 lesion-local loss。

#### 2. Step 14A：图像质量瓶颈诊断

位置：

```text
code/ultra/14a_quality_diagnosis
```

目的：

```text
判断当前生成 MRI 质量不足到底来自哪里：
VAE 重建能力不足，
diffusion 去噪不足，
condition 信息不足，
还是 decoder / image-space texture 不足。
```

核心比较：

```text
real MRI
VAE reconstruction
Step 12 / Step 13 generated MRI
```

如果 reconstruction 已经模糊，优先做 Step 14B。
如果 reconstruction 清楚但 generated sample 差，优先做 Step 16。

#### 3. Step 14B：高质量 autoencoder / decoder

位置：

```text
code/ultra/14b_high_quality_autoencoder
```

目的：

```text
训练更强的 MRI autoencoder，
让 latent diffusion 解码后可以得到更清晰、更像真实 MRI 的图像。
```

重点指标：

```text
reconstruction MAE / MSE
lesion boundary preservation
brain tissue contrast
artifact reduction
latent scale stability
```

如果目标是高质量 MRI 生成，这一步是关键，不应该只继续加长旧 Step 12 的训练。

#### 4. Step 15：anatomy / pseudo-tissue conditioning

位置：

```text
code/ultra/15_anatomy_conditioning
```

目的：

```text
构建更强的解剖结构条件，让模型不仅知道 lesion 在哪里，
还知道脑组织结构、脑区前景和可能的组织类别。
```

条件可以包括：

```text
brain foreground
CSF
white matter
gray matter
lesion mask
lesion size / pattern
```

如果组织标签来自外部模型，论文中必须写成 pseudo anatomy condition / weak anatomy condition，
不能写成真实人工 tissue label。

#### 5. Step 16：anatomy + lesion label-conditioned diffusion

位置：

```text
code/ultra/16_label_conditioned_diffusion
```

目的：

```text
训练真正的高质量、可控 MRI 生成主模型。
```

输入：

```text
noise latent z_t
timestep t
high-quality latent from Step 14B
anatomy / tissue condition from Step 15
lesion mask and lesion metadata
```

目标：

```text
同时提高 anatomy realism、lesion controllability 和 image fidelity。
```

#### 6. Step 17：image-space refinement / super-resolution

位置：

```text
code/ultra/17_image_refinement
```

目的：

```text
当 Step 16 的整体结构合理但纹理仍不够真实时，
使用图像空间 refinement 改善边界、纹理和局部细节。
```

注意：

```text
Step 17 不是主生成模型，
它只应该作为 Step 16 后面的质量增强模块。
```

#### 7. Step 18：downstream segmentation validation

位置：

```text
code/ultra/18_downstream_validation
```

目的：

```text
最终证明 synthetic MRI 是否真的有科研和临床任务价值。
```

推荐实验组：

```text
Real only
Real + traditional augmentation
Real + copy-paste
Real + Step 12/13 synthetic
Real + upgraded synthetic
Synthetic only
```

核心指标：

```text
Dice
lesion recall / sensitivity
precision
HD95
small-lesion recall
large-lesion Dice
```

### 四、现在最应该继续的实验

当前最应该先做：

```text
1. 运行 Step 13b 正式 stress test。
2. 读取 Step 13b 的 failure cases，重点看 small / focal / right 等失败模式。
3. 同步开始 Step 14A，判断图像质量瓶颈是否来自 VAE。
4. 如果 VAE 重建质量差，优先进入 Step 14B。
5. 如果 VAE 重建质量可以，进入 Step 15 / Step 16，训练主生成模型。
```

本地 smoke test 指令：

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/13b_controllability_stress/run_ultra_stress_test.ps1 -MaxCases 4 -NumRepeats 1 -SampleName ultra_smoke
```

服务器正式运行指令：

```bash
CONDA_ENV=base \
MAX_CASES=12 \
NUM_REPEATS=4 \
SEED=20260624 \
DEVICE=cuda \
bash code/ultra/13b_controllability_stress/run_ultra_stress_test.sh
```

### 五、当前科研判断

现在的方法路线是科学的，但还不是终点：

```text
Step 13 / Step 13b 证明可控性；
Step 14A 找质量瓶颈；
Step 14B 解决 latent decoder / reconstruction 上限；
Step 15 / Step 16 构建真正高质量、可控的 MRI 主生成模型；
Step 17 做图像细节增强；
Step 18 证明生成数据对真实下游任务有价值。
```

---

## 2026-06-25 Update: Step 13b completed and Step 14A entered

### Step 13b controllability stress test completed

正式运行目录：

```text
code/ultra/13b_controllability_stress/evaluation/ultra_step13b_20260624_221010
```

配套输出：

```text
code/ultra/13b_controllability_stress/selection/ultra_step13b_20260624_221010
code/ultra/13b_controllability_stress/samples/ultra_step13b_20260624_221010
code/ultra/13b_controllability_stress/figures/ultra_step13b_20260624_221010/counterfactual_montage.png
```

核心结果：

```text
selected_cases: 12
generated MRI samples: 200
pairwise comparisons: 672
primary same_foreground_different_lesion comparisons: 624
failure_count: 1

localization_ratio_mean: 4.671872
interior_localization_ratio_mean: 5.697375
pass_localization_fraction: 0.998397
pass_interior_localization_fraction: 0.998397
```

病例覆盖：

```text
volume_group: small 4, medium 2, large 6
pattern: multifocal 4, diffuse 6, focal 2
hemisphere: bilateral 9, right 2, left 1
injury_severity: mild 4, moderate 2, severe 6
```

唯一失败病例：

```text
subject_id: 453
condition_index: 73
volume_group: small
pattern: focal
hemisphere: right
comparison: lesion_73 vs zero_lesion
localization_ratio: 0.567353
interior_localization_ratio: 0.683124
```

当前可声称：

```text
Step 13b 支持当前 Step 12 / Step 13 模型具有可测量、总体稳定的 lesion-condition responsiveness。
在固定 foreground / anatomy、只改变 lesion condition 的主测试中，lesion union 区域变化显著强于 non-lesion foreground / interior 区域变化。
```

当前不能声称：

```text
不能写成完全精确、完全局部、临床级的 lesion controllability。
montage 和 boundary_to_interior_ratio 仍显示存在 brain-boundary / global residual difference。
small focal right lesion 仍有失败案例。
```

推荐论文表述：

```text
The stress test demonstrates measurable and mostly localized lesion-condition responsiveness across representative lesion sizes and patterns, while residual boundary/global changes and a small focal failure case indicate that controllability is not yet perfectly localized.
```

### Step 14A quality diagnosis started

Step 14A 位置：

```text
code/ultra/14a_quality_diagnosis
```

已新增可运行诊断脚本：

```text
code/ultra/14a_quality_diagnosis/scripts/compare_real_recon_sample.py
code/ultra/14a_quality_diagnosis/run_quality_diagnosis.ps1
code/ultra/14a_quality_diagnosis/run_quality_diagnosis.sh
```

已完成初版诊断运行：

```text
code/ultra/14a_quality_diagnosis/outputs/step14a_initial_20260625
code/ultra/14a_quality_diagnosis/figures/step14a_initial_20260625/real_vs_recon_vs_sample.png
```

诊断输入：

```text
Step 8 VAE reconstruction pairs:
code/step_8_3d_vae/step8-success-best-output/reconstructions

Step 13b generated samples:
code/ultra/13b_controllability_stress/samples/ultra_step13b_20260624_221010/generated_mri
```

Step 14A 初步结果：

```text
reconstruction_pairs: 4
generated_samples_measured: 200

recon_mae_mean: 0.044136
recon_rmse_mean: 0.105341
recon_pearson_corr_mean: 0.978891
recon_ssim3d_global_mean: 0.978309

real_gradient_energy_mean: 0.028941
recon_gradient_energy_mean: 0.025052
generated_gradient_energy_mean: 0.023130

lesion_mae_to_nonlesion_mae_ratio: 2.555538
recon_gradient_energy_ratio: 0.865622
generated_gradient_energy_ratio_to_real: 0.799214
```

解释：

```text
Step 8 VAE reconstruction 的全局结构指标较好，但 lesion 区域误差约为 non-lesion 区域的 2.56 倍。
reconstruction 和 generated sample 的 gradient energy 均低于 real MRI，说明边界、高频纹理和细节已经在 autoencoder / decoder 阶段出现损失。
Step 13b generated samples 的质感/锐度进一步低于 real MRI。
```

当前科研判断：

```text
Step 14A 初步支持图像质量瓶颈主要来自 autoencoder / decoder 的细节保持能力，而不应该继续盲目加长旧 Step 12 diffusion 训练。
```

下一步建议：

```text
进入 Step 14B: high-quality autoencoder / decoder。
重点加入 lesion-region weighted reconstruction、edge / gradient preservation、可能的 perceptual / feature loss，并重新评估 lesion boundary、brain boundary 和 high-frequency detail。
```
---

## 2026-06-25 Update: Step 14B implementation pass

Step 14B directory:

```text
code/ultra/14b_high_quality_autoencoder
```

Implemented runnable components:

```text
scripts/train_high_quality_autoencoder.py
scripts/evaluate_autoencoder.py
scripts/export_reencoded_latents.py
run_train_high_quality_autoencoder.ps1
run_evaluate_autoencoder.ps1
run_export_reencoded_latents.ps1
run_train_high_quality_autoencoder.sh
run_evaluate_autoencoder.sh
run_export_reencoded_latents.sh
```

Training objective:

```text
weighted reconstruction L1
lesion-region weighting
foreground weighting
gradient preservation loss
high-frequency preservation loss
small KL regularization
```

Evaluation gate:

```text
mae_mean
rmse_mean
ssim3d_global_mean
gradient_mae_mean
high_frequency_mae_mean
recon_gradient_energy_ratio_mean
lesion_mae_mean
lesion_to_nonlesion_mae_ratio_mean
lesion_boundary_mae_mean
```

Handoff artifact for Step 16:

```text
code/ultra/14b_high_quality_autoencoder/outputs/reencoded_latents/reencoded_latents.pt
code/ultra/14b_high_quality_autoencoder/outputs/reencoded_latents/reencoded_latent_metadata.csv
code/ultra/14b_high_quality_autoencoder/outputs/reencoded_latents/reencoded_latent_summary.json
```

Important implementation note:

```text
Step 14B keeps the Step 8 latent spatial contract by default:
1 x 128 x 128 x 128 MRI -> 8 x 16 x 16 x 16 latent -> 1 x 128 x 128 x 128 MRI.
Warm-start loading now skips incompatible tensor shapes, so a wider Step 14B model
can still reuse compatible Step 8 weights when possible.
```

Next action:

```text
Run a short Step 14B smoke training, evaluate the checkpoint, then run full
training if lesion/boundary/high-frequency metrics move in the desired direction.
After acceptance, export reencoded latents for Step 16 label-conditioned diffusion.
```

---

## 2026-06-26 Update: Step 14B reencoded latents exported

Exported Step 14B latent handoff artifact:

```text
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24_reencoded_latents
```

Source checkpoint:

```text
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24/checkpoints/best.pt
```

Export summary:

```text
num_cases: 78
latent_shape: 8 x 16 x 16 x 16
latent_source: mu
latent_mean: -0.028740
latent_std: 0.808813
latent_min: -12.361865
latent_max: 10.353463
```

Files:

```text
reencoded_latents.pt
reencoded_latent_metadata.csv
reencoded_latent_summary.json
```

Interpretation:

```text
Step 14B now has a complete downstream handoff artifact. This can be used as the
high-quality latent input candidate for Step 16 label-conditioned diffusion.
Because Step 14B still smooths high-frequency image detail, Step 16 should be
treated as a controlled comparison against the older Step 12 / Step 13 latent
pipeline rather than an automatic final upgrade.
```

---

## 2026-06-26 Update: Step 14B bc24 training finished and analyzed

Finished Step 14B run:

```text
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24
```

Configuration:

```text
dataset: BONBID_HIE
split: train
train_cases: 66
val_cases: 12
epochs: 300
batch_size: 1
base_channels: 24
latent_channels: 8
latent_shape: 8 x 16 x 16 x 16
warm_start_checkpoint: code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt
objective: weighted_l1 + gradient_l1 + high_frequency_l1 + kl
```

Important training behavior:

```text
best checkpoint by val_loss: epoch 4
min val_lesion_l1 in history: around epoch 30
last epoch 300 is worse than early checkpoints
```

Training curve summary:

```text
epoch 4:
  val_loss: 0.045527
  val_global_l1: 0.027936
  val_lesion_l1: 0.093923

epoch 30:
  val_loss: 0.045964
  val_global_l1: 0.028219
  val_lesion_l1: 0.090695

epoch 300:
  val_loss: 0.053235
  val_global_l1: 0.032875
  val_lesion_l1: 0.121879
```

Interpretation:

```text
The 300-epoch run is not monotonically beneficial. It overfits / degrades after
the early stage. Do not use the epoch 300 checkpoint as the main Step 14B model.
Use checkpoints/best.pt as the primary candidate.
```

Best checkpoint:

```text
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24/checkpoints/best.pt
```

Best checkpoint evaluation:

```text
code/ultra/14b_high_quality_autoencoder/evaluation/step14b_hq_300ep_bc24_best_eval
code/ultra/14b_high_quality_autoencoder/figures/step14b_hq_300ep_bc24_best_eval/real_vs_reconstruction.png
```

Core Step 14B best metrics:

```text
mae_mean: 0.027932
rmse_mean: 0.076166
ssim3d_global_mean: 0.988649
gradient_mae_mean: 0.016834
high_frequency_mae_mean: 0.016303
recon_gradient_energy_ratio_mean: 0.792383
lesion_mae_mean: 0.093816
nonlesion_foreground_mae_mean: 0.025106
lesion_to_nonlesion_mae_ratio_mean: 3.735414
lesion_boundary_mae_mean: 0.095867
```

Coarse comparison with previous Step 8 / Step 14A reconstruction metrics:

```text
global MAE: 0.0441 -> 0.0279, improved by about 36.7%
RMSE: 0.1053 -> 0.0762, improved by about 27.7%
SSIM: 0.9783 -> 0.9886, improved
lesion MAE: 0.1040 -> 0.0938, improved by about 9.8%
```

Remaining limitation:

```text
Step 14B best improves global reconstruction and modestly improves lesion-region
error, but it does not fully solve high-frequency / boundary realism. The
reconstruction gradient-energy ratio is about 0.792, lower than the Step 14A
old-VAE ratio of about 0.866. Visual montage also shows smoother reconstruction
and residual differences along cortex / brain boundary / fine texture regions.
```

Current scientific claim:

```text
Step 14B provides a better global autoencoder baseline and a usable high-quality
latent candidate for downstream Step 16, but it should not be described as fully
solving MRI texture or lesion-boundary fidelity.
```

Next research action:

```text
1. Export reencoded latents from Step 14B best.pt.
2. Use those latents as the Step 16 label-conditioned diffusion input candidate.
3. Keep Step 14B best.pt as the current autoencoder candidate.
4. In parallel, consider a short tuned Step 14B rerun with stronger gradient /
   high-frequency loss and early stopping around 25-50 epochs.
```
---

## 2026-06-26 Update: Step 16 conditioned dataset initialized

Built Step 16 conditioned latent dataset by combining:

```text
Step 14B reencoded latents:
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24_reencoded_latents/reencoded_latents.pt

Step 11 lesion / foreground conditions:
code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt
```

Output:

```text
code/ultra/16_label_conditioned_diffusion/conditioned_dataset/step16_conditioned_latents.pt
code/ultra/16_label_conditioned_diffusion/conditioned_dataset/step16_conditioned_metadata.csv
code/ultra/16_label_conditioned_diffusion/conditioned_dataset/step16_conditioned_summary.json
```

Summary:

```text
num_cases: 78
latent_shape: 8 x 16 x 16 x 16
condition_shape: 2 x 16 x 16 x 16
condition_channel_names: lesion, foreground
latent_mean: -0.028740
latent_std: 0.808813
lesion_condition_mean: 0.020840
foreground_condition_mean: 0.839932
```

Implemented Step 16 bridge scripts:

```text
code/ultra/16_label_conditioned_diffusion/scripts/build_step16_conditioned_latents.py
code/ultra/16_label_conditioned_diffusion/run_build_step16_conditioned_latents.sh
code/ultra/16_label_conditioned_diffusion/run_train_step16_from_step12.sh
```

Next runnable Step 16 training command:

```bash
CONDA_ENV=base \
RUN_NAME=step16_hq_latent_ldm_600ep_bs8_mc64 \
EPOCHS=600 \
BATCH_SIZE=8 \
MODEL_CHANNELS=64 \
DEVICE=cuda \
bash code/ultra/16_label_conditioned_diffusion/run_train_step16_from_step12.sh
```

Scientific interpretation:

```text
This Step 16 candidate reuses the proven Step 12 lesion-aware diffusion trainer
but swaps in Step 14B high-quality autoencoder latents. It is a controlled
comparison against the old Step 12 / Step 13 latent pipeline, not yet the final
full anatomy + pseudo-tissue conditioned model.
```

Linux portability fix:

```text
The first Step 16 conditioned_latents.pt built on Windows contained pathlib Path
objects and failed to load on Linux / Python 3.9 with:
ModuleNotFoundError: No module named 'pathlib._local'; 'pathlib' is not a package

Fixed scripts:
code/ultra/14b_high_quality_autoencoder/scripts/export_reencoded_latents.py
code/ultra/16_label_conditioned_diffusion/scripts/build_step16_conditioned_latents.py

Both now sanitize torch payload metadata before torch.save, converting Path
objects to portable strings.
```

Action after fix:

```text
Rebuild Step 14B reencoded_latents.pt and Step 16 conditioned_latents.pt before
restarting Step 16 training on Linux.
```

---

## 2026-06-26 Update: Step 16 HQ-latent diffusion training finished

Finished Step 16 run:

```text
code/ultra/16_label_conditioned_diffusion/outputs/step16_hq_latent_ldm_600ep_bs8_mc64_20260626_184950
```

Configuration:

```text
conditioned_latent_path:
  code/ultra/16_label_conditioned_diffusion/conditioned_dataset/step16_conditioned_latents.pt

num_latents: 78
train_count: 66
val_count: 12
latent_shape: 8 x 16 x 16 x 16
condition_shape: 2 x 16 x 16 x 16
condition_channel_names: lesion, foreground
epochs: 600
batch_size: 8
model_channels: 64
timesteps: 1000
learning_rate: 2e-4
lesion_condition_scale: 2.0
foreground_condition_scale: 0.5
lesion_loss_weight: 3.0
foreground_loss_weight: 0.25
```

Training result:

```text
first epoch val_weighted_noise_mse: 0.933309
best epoch: 219
best train_weighted_noise_mse: 0.088893
best val_weighted_noise_mse: 0.040265
last epoch: 600
last train_weighted_noise_mse: 0.125565
last val_weighted_noise_mse: 0.349361
```

Checkpoint to use:

```text
code/ultra/16_label_conditioned_diffusion/outputs/step16_hq_latent_ldm_600ep_bs8_mc64_20260626_184950/checkpoints/best.pt
```

Interpretation:

```text
Step 16 training succeeded and produced a valid best checkpoint. The denoising
objective converged strongly from about 0.93 to 0.040 on validation, but the
late epochs degrade substantially. Do not use the final epoch state; use best.pt.

The best validation denoising loss is very close to the previous Step 12 run
(Step 12 best val_weighted_noise_mse about 0.040805; Step 16 about 0.040265).
This means the HQ latent replacement did not obviously improve the diffusion
training objective alone. The real test now must be sampling + decoding image
quality and controllability, not training loss alone.
```

Next action:

```text
Sample Step 16 best.pt with matched Step 14B decoder, then compare against
Step 12 / Step 13 outputs on image quality, lesion localization, gradient energy,
and lesion/non-lesion contrast.
```

Implemented Step 16 sampling bridge:

```text
code/ultra/16_label_conditioned_diffusion/scripts/sample_step16_hq_latent_diffusion.py
code/ultra/16_label_conditioned_diffusion/run_sample_step16_hq_latent_ldm.sh
```

Important:

```text
Do not sample Step 16 with the old Step 12 sampler unless it is modified to use
the Step 14B decoder. Step 16 latents must be decoded with:
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24/checkpoints/best.pt
```

Next runnable sampling commands:

```bash
CONDA_ENV=base \
DIFFUSION_CHECKPOINT=code/ultra/16_label_conditioned_diffusion/outputs/step16_hq_latent_ldm_600ep_bs8_mc64_20260626_184950/checkpoints/best.pt \
CONDITION_INDICES=0 \
SAMPLE_NAME=step16_idx0_repeat8_full \
NUM_SAMPLES=8 \
SEED=20260626 \
DEVICE=cuda \
bash code/ultra/16_label_conditioned_diffusion/run_sample_step16_hq_latent_ldm.sh

CONDA_ENV=base \
DIFFUSION_CHECKPOINT=code/ultra/16_label_conditioned_diffusion/outputs/step16_hq_latent_ldm_600ep_bs8_mc64_20260626_184950/checkpoints/best.pt \
ZERO_CONDITION=1 \
SAMPLE_NAME=step16_zero_repeat8 \
NUM_SAMPLES=8 \
SEED=20260626 \
DEVICE=cuda \
bash code/ultra/16_label_conditioned_diffusion/run_sample_step16_hq_latent_ldm.sh
```

---

## 2026-06-26 Update: Step 16 zero-condition sampling checked

Checked zero-condition samples:

```text
code/ultra/16_label_conditioned_diffusion/samples/step16_zero_repeat8_20260626_193136
```

Sampling configuration:

```text
diffusion_checkpoint:
  code/ultra/16_label_conditioned_diffusion/outputs/step16_hq_latent_ldm_600ep_bs8_mc64_20260626_184950/checkpoints/best.pt

autoencoder_checkpoint:
  code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24/checkpoints/best.pt

condition_mode: zero
zero_condition: true
num_samples: 8
latent_shape: 8 x 16 x 16 x 16
condition_shape: 2 x 16 x 16 x 16
```

QC outputs:

```text
generated_qc_metrics.csv
generated_qc_summary.json
generated_montage.png
```

Zero-condition QC summary:

```text
count: 8
dynamic_range_p01_p99_mean: 1.861283
foreground_fraction_mean: 0.995901
gradient_energy_mean: 0.020210
mean_mean: -0.647131
std_mean: 0.490291
min_mean: -0.996910
max_mean: 1.000000
```

Interpretation:

```text
The zero-condition samples are valid non-empty MRI-like volumes and were decoded
with the correct Step 14B autoencoder. However, the montage shows smooth / blocky
texture and weak anatomical sharpness. Gradient energy is lower than real MRI
and lower than Step 14B reconstruction targets, so this cannot yet be claimed as
high-fidelity generation.

This zero-condition run is useful as a negative/control sample set. The next
required check is full-condition sampling with matched lesion masks, followed by
comparison against this zero-condition control.
```

---

## 2026-06-26 Update: Step 16 idx0 full-condition sampling checked

Checked full-condition samples:

```text
code/ultra/16_label_conditioned_diffusion/samples/step16_idx0_repeat8_full_20260626_193823
```

Sampling configuration:

```text
diffusion_checkpoint:
  code/ultra/16_label_conditioned_diffusion/outputs/step16_hq_latent_ldm_600ep_bs8_mc64_20260626_184950/checkpoints/best.pt

autoencoder_checkpoint:
  code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24/checkpoints/best.pt

condition_mode: full
condition_index: 0
subject_id: 010
lesion_fraction_image: 0.062908
lesion_fraction_condition: 0.055665
num_samples: 8
```

QC summary:

```text
count: 8
dynamic_range_p01_p99_mean: 1.839128
foreground_fraction_mean: 0.995524
gradient_energy_mean: 0.026191
mean_mean: -0.556497
std_mean: 0.501400
min_mean: -0.998600
max_mean: 1.000000
```

Comparison to Step 16 zero-condition sample set:

```text
zero gradient_energy_mean: 0.020210
full gradient_energy_mean: 0.026191
```

Paired full-vs-zero difference using upsampled condition mask:

```text
global_abs_diff_mean: 0.167231
lesion_abs_diff_mean: 0.319447
nonlesion_foreground_abs_diff_mean: 0.188767
outside_foreground_abs_diff_mean: 0.078357
lesion_to_nonlesion_foreground_diff_ratio: 1.694832
```

Interpretation:

```text
Step 16 full-condition sampling is valid and the lesion condition has measurable
localized influence: full-vs-zero differences are stronger in the lesion region
than in non-lesion foreground. However, visual montage still shows blocky /
over-smoothed anatomy. The controllability signal exists, but image realism is
not yet strong enough for a final high-fidelity claim.
```

---

## 2026-06-26 Update: Step 14B grad/frequency 50ep rerun evaluated

Finished rerun:

```text
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_gradfreq_50ep_bc24
```

Configuration changes relative to previous Step 14B bc24:

```text
epochs: 50 instead of 300
base_channels: 24
gradient_loss_weight: 1.0 instead of 0.5
high_frequency_loss_weight: 0.75 instead of 0.25
lesion_loss_weight: 4.0
foreground_loss_weight: 0.5
warm_start_checkpoint: Step 8 best.pt
```

Best checkpoint:

```text
best_epoch: 12
best_val_loss: 0.064010
best_val_global_l1: 0.027513
best_val_lesion_l1: 0.092546
```

Evaluation:

```text
code/ultra/14b_high_quality_autoencoder/evaluation/step14b_hq_gradfreq_50ep_bc24_best_eval
code/ultra/14b_high_quality_autoencoder/figures/step14b_hq_gradfreq_50ep_bc24_best_eval/real_vs_reconstruction.png
```

Comparison with previous Step 14B bc24 best:

```text
metric                              old_bc24        gradfreq_50ep
mae_mean                            0.027932        0.027497
rmse_mean                           0.076166        0.076075
ssim3d_global_mean                  0.988649        0.988681
high_frequency_mae_mean             0.016303        0.016185
recon_gradient_energy_ratio_mean    0.792383        0.797569
lesion_mae_mean                     0.093816        0.092604
nonlesion_foreground_mae_mean       0.025106        0.024388
lesion_boundary_mae_mean            0.095867        0.094998
```

Interpretation:

```text
The grad/frequency rerun is a small improvement over the previous Step 14B bc24
baseline. It modestly improves global MAE, lesion MAE, high-frequency MAE, and
lesion-boundary MAE. However, recon_gradient_energy_ratio only improves from
about 0.792 to about 0.798, far below the desired >= 0.86 target.

Visual montage remains similar to the old Step 14B: cleaner than Step 8 but
still visibly smooth, with residual boundary and fine-texture loss. This is not
a high-frequency fidelity breakthrough.
```

Current decision:

```text
Use gradfreq_50ep as the slightly better Step 14B candidate if refreshing Step 16,
but do not expect it to fully solve Step 16 blocky / smooth output. The next
large improvement likely needs either a better decoder architecture, stronger
image-space refinement, or a perceptual/adversarial/patch texture objective,
not just modest gradient/high-frequency weight tuning.
```

---

## 2026-06-26 Update: Step 14B next improvement plan - deterministic mu reconstruction

Reason:

```text
The grad/frequency 50ep rerun only modestly improved Step 14B. The remaining
problem is persistent smooth / blocky reconstruction. Since downstream Step 16
uses re-encoded mu latents, Step 14B training should be aligned with deterministic
mu decoding instead of stochastic VAE sampling during reconstruction.
```

Implemented script change:

```text
code/ultra/14b_high_quality_autoencoder/scripts/train_high_quality_autoencoder.py
```

New argument:

```text
--reconstruction-latent-source sample
--reconstruction-latent-source mu
```

Smoke test:

```text
run_name: step14b_mu_smoke_codex
epochs: 1
limit_cases: 2
base_channels: 24
reconstruction_latent_source: mu
warm_start compatible: 70
smoke result: successful
```

Next recommended training command:

```bash
python code/ultra/14b_high_quality_autoencoder/scripts/train_high_quality_autoencoder.py \
  --run-name step14b_hq_mu_gradfreq_50ep_bc24 \
  --epochs 50 \
  --batch-size 1 \
  --base-channels 24 \
  --latent-channels 8 \
  --reconstruction-latent-source mu \
  --gradient-loss-weight 1.0 \
  --high-frequency-loss-weight 0.75 \
  --lesion-loss-weight 4.0 \
  --foreground-loss-weight 0.5 \
  --kl-weight 1e-5 \
  --learning-rate 8e-5 \
  --device cuda \
  --warm-start-checkpoint code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt
```

Evaluation target:

```text
The key question is whether deterministic mu reconstruction improves decoder
sharpness and downstream latent consistency without hurting lesion metrics.
Compare against:
step14b_hq_300ep_bc24
step14b_hq_gradfreq_50ep_bc24
```

---

## 2026-06-26 Update: Step 14B mu + grad/frequency 50ep evaluated

Finished run:

```text
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_mu_gradfreq_50ep_bc24
```

Configuration:

```text
base_channels: 24
latent_channels: 8
epochs: 50
reconstruction_latent_source: mu
gradient_loss_weight: 1.0
high_frequency_loss_weight: 0.75
lesion_loss_weight: 4.0
foreground_loss_weight: 0.5
kl_weight: 1e-5
warm_start_checkpoint: Step 8 best.pt
```

Best checkpoint:

```text
checkpoint: code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_mu_gradfreq_50ep_bc24/checkpoints/best.pt
best_epoch: 14
best_val_loss: 0.063658
best_val_global_l1: 0.027535
best_val_lesion_l1: 0.094865
best_val_gradient_l1: 0.021578
best_val_high_frequency_l1: 0.016167
```

Evaluation:

```text
code/ultra/14b_high_quality_autoencoder/evaluation/step14b_hq_mu_gradfreq_50ep_bc24_best_eval
code/ultra/14b_high_quality_autoencoder/figures/step14b_hq_mu_gradfreq_50ep_bc24_best_eval/real_vs_reconstruction.png
```

Comparison against previous Step 14B grad/frequency 50ep:

```text
metric                              gradfreq_50ep   mu_gradfreq_50ep
mae_mean                            0.027497        0.027536
rmse_mean                           0.076075        0.075823
ssim3d_global_mean                  0.988681        0.988739
high_frequency_mae_mean             0.016185        0.016104
recon_gradient_energy_ratio_mean    0.797569        0.788857
lesion_mae_mean                     0.092604        0.094862
nonlesion_foreground_mae_mean       0.024388        0.024423
lesion_boundary_mae_mean            0.094998        0.095961
```

Interpretation:

```text
The deterministic mu reconstruction experiment is mixed rather than clearly
better. It slightly improves RMSE, SSIM, and high-frequency MAE, but it worsens
the metrics that matter most for lesion-aware generation: gradient-energy
preservation, lesion MAE, non-lesion foreground MAE, and lesion-boundary MAE.

Visual montage remains smooth and does not show a meaningful texture or lesion
boundary breakthrough. The final epoch also has worse validation loss than the
best checkpoint, so use best.pt if this run is ever used.
```

Current decision:

```text
Do not replace step14b_hq_gradfreq_50ep_bc24 with
step14b_hq_mu_gradfreq_50ep_bc24 for the main lesion-aware pipeline.

Current preferred Step 14B candidate:
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_gradfreq_50ep_bc24/checkpoints/best.pt

Use mu_gradfreq only if the priority is marginally better global RMSE / SSIM,
not lesion or boundary fidelity.
```

---

## 2026-06-29 Update: Step 14B edge finetune 80ep evaluated

Finished run:

```text
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_finetune_edge80ep_bc24
```

Configuration:

```text
warm_start_checkpoint: step14b_hq_gradfreq_50ep_bc24/checkpoints/best.pt
base_channels: 24
latent_channels: 8
epochs: 80
learning_rate: 3e-5
reconstruction_latent_source: sample
gradient_loss_weight: 1.25
high_frequency_loss_weight: 1.0
lesion_loss_weight: 5.0
foreground_loss_weight: 0.5
kl_weight: 5e-5
```

Training history:

```text
best_loss_epoch: 7
best_val_loss: 0.072805
best_val_global_l1: 0.026816
best_val_lesion_l1: 0.092313
best_val_gradient_l1: 0.021507
best_val_high_frequency_l1: 0.016070

best_lesion_epoch: 42
best_lesion_l1: 0.090775

final_epoch: 80
final_val_loss: 0.074493
final_val_global_l1: 0.027785
final_val_lesion_l1: 0.093008
```

Only `best.pt`, epoch 25/50/75, and epoch 80 are saved, so the usable promoted
checkpoint is the epoch 7 best-loss checkpoint:

```text
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_finetune_edge80ep_bc24/checkpoints/best.pt
```

Evaluation:

```text
code/ultra/14b_high_quality_autoencoder/evaluation/step14b_hq_finetune_edge80ep_bc24_best_eval
code/ultra/14b_high_quality_autoencoder/figures/step14b_hq_finetune_edge80ep_bc24_best_eval/real_vs_reconstruction.png
```

Comparison against previous preferred Step 14B grad/frequency 50ep:

```text
metric                              gradfreq_50ep   edge80ep_best
mae_mean                            0.027497        0.026806
rmse_mean                           0.076075        0.075501
ssim3d_global_mean                  0.988681        0.988859
gradient_mae_mean                   0.016851        0.016739
high_frequency_mae_mean             0.016185        0.016019
recon_gradient_energy_ratio_mean    0.797569        0.800949
lesion_mae_mean                     0.092604        0.092251
nonlesion_foreground_mae_mean       0.024388        0.023760
lesion_boundary_mae_mean            0.094998        0.095397
```

Interpretation:

```text
The edge finetune is the best Step 14B checkpoint so far by overall validation
metrics. It improves global MAE/RMSE/SSIM, gradient MAE, high-frequency MAE,
gradient-energy ratio, lesion MAE, and non-lesion foreground MAE versus
gradfreq_50ep.

The one regression is lesion-boundary MAE, which is slightly worse
(0.095397 vs 0.094998). Visual montage still shows smooth reconstruction and no
major texture breakthrough, but the run is a legitimate small improvement.

Training past the early best checkpoint does not help overall validation loss.
The final epoch is worse than best.pt. Epoch 42 had the best validation lesion
L1 but was not saved, so it cannot currently be promoted without rerunning or
changing checkpoint-save policy.
```

Current decision:

```text
Promote step14b_hq_finetune_edge80ep_bc24/checkpoints/best.pt as the current
preferred Step 14B candidate for general reconstruction / Step 16 refresh.

If optimizing strictly for lesion-boundary MAE, keep gradfreq_50ep as a close
alternative. For the main pipeline, edge80ep_best is now the better candidate.
```

---

## 2026-06-29 Update: Step 14B lesion-first training support

Reason:

```text
For the lesion-aware generation objective, the global composite validation loss
is not always the best selection criterion. The edge80ep run showed this clearly:
epoch 7 had the best val_loss, while epoch 42 had the best val_lesion_l1.
Because epoch 42 was not saved, the lesion-best checkpoint could not be promoted.
```

Script updated:

```text
code/ultra/14b_high_quality_autoencoder/scripts/train_high_quality_autoencoder.py
```

New checkpoint policy:

```text
best.pt: saved by lowest val_loss
best_lesion.pt: saved by lowest val_lesion_l1
epoch_XXXX.pt: still saved by save_every / final epoch
```

New optional objective term:

```text
--lesion-boundary-loss-weight
```

Default is `0.0`, so previous commands keep the old behavior. When enabled, the
training objective adds L1 error around the lesion boundary band. This directly
targets the metric that edge80ep slightly regressed:

```text
lesion_boundary_mae_mean: 0.094998 -> 0.095397
```

Recommended next experiment:

```text
Continue from edge80ep_best with lower LR, keep lesion emphasis, add a small
lesion-boundary loss, and rely on best_lesion.pt as the primary checkpoint if
the goal is lesion precision.
```

---

## 2026-07-02 Update: Step 14B lesion-boundary 60ep bc24 evaluated

Finished / inspected run:

```text
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_lesion_boundary60ep_bc24
```

Configuration:

```text
warm_start_checkpoint: step14b_hq_finetune_edge80ep_bc24/checkpoints/best.pt
epochs_requested: 60
history_epochs_present: 6
base_channels: 24
latent_channels: 8
learning_rate: 2e-5
reconstruction_latent_source: sample
gradient_loss_weight: 1.25
high_frequency_loss_weight: 1.0
lesion_loss_weight: 5.5
lesion_boundary_loss_weight: 0.5
foreground_loss_weight: 0.5
kl_weight: 5e-5
```

Checkpoints:

```text
best.pt: epoch 1, selected by val_loss
best_lesion.pt: epoch 2, selected by val_lesion_l1
```

Evaluation:

```text
code/ultra/14b_high_quality_autoencoder/evaluation/step14b_hq_lesion_boundary60ep_bc24_best_eval
code/ultra/14b_high_quality_autoencoder/evaluation/step14b_hq_lesion_boundary60ep_bc24_best_lesion_eval
```

Comparison against current preferred edge80ep_best:

```text
metric                              edge80ep_best   boundary_best   boundary_best_lesion
mae_mean                            0.026806        0.027010        0.027336
rmse_mean                           0.075501        0.075863        0.076323
ssim3d_global_mean                  0.988859        0.988807        0.988561
gradient_mae_mean                   0.016739        0.016747        0.016804
high_frequency_mae_mean             0.016019        0.016011        0.016027
recon_gradient_energy_ratio_mean    0.800949        0.796604        0.801192
lesion_mae_mean                     0.092251        0.094042        0.092673
nonlesion_foreground_mae_mean       0.023760        0.023873        0.024295
lesion_boundary_mae_mean            0.095397        0.095303        0.102217
```

Interpretation:

```text
This run should not replace edge80ep_best. The best.pt checkpoint slightly
improves lesion-boundary MAE versus edge80ep_best, but worsens global MAE/RMSE,
SSIM, gradient-energy ratio, lesion MAE, and non-lesion foreground MAE.

The best_lesion.pt checkpoint does not beat edge80ep_best on lesion MAE and
substantially worsens lesion-boundary MAE. Visual montages remain similarly
smooth, with no clear reconstruction fidelity breakthrough.

The run also appears incomplete: run_config requested 60 epochs, but
training_history contains only 6 epochs and no epoch_0010 checkpoint exists.
```

Current decision:

```text
Keep step14b_hq_finetune_edge80ep_bc24/checkpoints/best.pt as the current
preferred bc24 Step 14B checkpoint.

Do not use step14b_hq_lesion_boundary60ep_bc24 for Step 16 refresh.

If continuing bc24, lower lesion_boundary_loss_weight below 0.5, for example
0.1-0.2, or wait for the bc32 Step8/Step14B capacity experiment because bc24
appears to be near its useful ceiling.
```

---

## 2026-07-02 Update: Step 8 bc32/lc8 500ep bs6 evaluated

Inspected run:

```text
code/step_8_3d_vae/outputs/step8_bc32_lc8_500ep_bs2
```

Note:

```text
The run name says bs2, but run_config records batch_size: 6.
```

Checkpoint:

```text
code/step_8_3d_vae/outputs/step8_bc32_lc8_500ep_bs2/checkpoints/best.pt
checkpoint_epoch: 473
compatible with Step14B bc32: 70/70 keys
```

Training summary:

```text
epochs: 500
best_epoch: 473
best_val_loss: 0.032974
best_val_recon_l1: 0.032709
best_val_kl: 2.653216
final_epoch: 500
final_val_loss: 0.033760
generalization_gap_last: 0.005572
```

Evaluation:

```text
code/step_8_3d_vae/outputs/step8_bc32_lc8_500ep_bs2/evaluation
```

Overall evaluation on 8 reconstruction pairs:

```text
mae_mean: 0.035245
rmse_mean: 0.092606
ssim3d_global_mean: 0.983915
gradient_mae_mean: 0.018908
lesion_mae_mean: 0.139446
nonlesion_mae_mean: 0.033951
lesion_contrast_preservation_ratio_mean: 0.698290
```

Fair comparison with old Step8 bc24 on the shared first 4 subjects:

```text
metric                              old_step8_bc24   new_step8_bc32
mae_mean                            0.044136         0.041961
rmse_mean                           0.105341         0.101866
ssim3d_global_mean                  0.978309         0.979480
gradient_mae_mean                   0.021740         0.021374
lesion_mae_mean                     0.104034         0.115015
nonlesion_mae_mean                  0.040709         0.039477
lesion_contrast_preservation_ratio  1.065401         0.712672
```

Interpretation:

```text
Step8 bc32 improves global reconstruction and gradient metrics versus the old
bc24 Step8 on the shared cases, but lesion fidelity is worse. In particular,
lesion MAE increases and lesion contrast preservation drops substantially.

This suggests that simply increasing Step8 capacity is not enough. The plain
Step8 objective is still global L1 + KL, so the model can improve average brain
reconstruction while sacrificing small lesion detail.
```

Current decision:

```text
Do not rush into Step14B bc32 only because Step8 bc32 is globally better.
First train a lesion-aware Step8 bc32 variant so the base latent space itself
preserves lesion signal better.
```

Implemented Step8 training support:

```text
code/step_8_3d_vae/train_3d_vae.py
```

New optional arguments:

```text
--lesion-loss-weight
--foreground-loss-weight
--gradient-loss-weight
--high-frequency-loss-weight
--lesion-boundary-loss-weight
--warm-start-checkpoint
```

New checkpoint policy:

```text
best.pt: saved by lowest val_loss
best_lesion.pt: saved by lowest val_lesion_l1
```

Default values preserve old Step8 behavior unless the new loss weights are set.

Warm-start support was added so lesion-aware Step8 can continue from the current
bc32 checkpoint instead of restarting from scratch:

```text
code/step_8_3d_vae/outputs/step8_bc32_lc8_500ep_bs2/checkpoints/best.pt
```

---

## 2026-07-02 Update: Step 8 bc32 lesion-aware finetune evaluated

Finished run:

```text
code/step_8_3d_vae/outputs/step8_bc32_lc8_lesion_ft120ep_bs4
```

Note:

```text
The run name says bs4, but run_config records batch_size: 6.
```

Configuration:

```text
warm_start_checkpoint: step8_bc32_lc8_500ep_bs2/checkpoints/best.pt
epochs: 120
base_channels: 32
latent_channels: 8
learning_rate: 2e-5
kl_weight: 1e-4
lesion_loss_weight: 4.0
foreground_loss_weight: 0.5
gradient_loss_weight: 0.5
high_frequency_loss_weight: 0.25
lesion_boundary_loss_weight: 0.1
```

Training checkpoint summary:

```text
best.pt: epoch 89, val_loss 0.060127, val_lesion_l1 0.078864
best_lesion.pt: epoch 10, val_loss 0.060319, val_lesion_l1 0.076415
final_epoch: 120, val_loss 0.060779, val_lesion_l1 0.079485
```

Checkpoint-specific evaluations were generated by re-decoding the same validation
cases from each checkpoint:

```text
code/step_8_3d_vae/outputs/step8_bc32_lc8_lesion_ft120ep_bs4_best_ckpt_eval/evaluation
code/step_8_3d_vae/outputs/step8_bc32_lc8_lesion_ft120ep_bs4_best_lesion_ckpt_eval/evaluation
```

Overall 8-pair checkpoint evaluation:

```text
metric                              lesion_best.pt   lesion_best_lesion.pt
mae_mean                            0.033895         0.034106
rmse_mean                           0.090569         0.090258
ssim3d_global_mean                  0.984396         0.984504
gradient_mae_mean                   0.018588         0.018633
lesion_mae_mean                     0.127606         0.124760
nonlesion_mae_mean                  0.032586         0.032905
lesion_contrast_preservation_ratio  0.659097         0.689453
```

Fair comparison on the shared first 4 subjects:

```text
metric                              old_bc24   plain_bc32   lesion_best   lesion_best_lesion
mae_mean                            0.044136   0.041961     0.040437      0.040659
rmse_mean                           0.105341   0.101866     0.099443      0.098967
ssim3d_global_mean                  0.978309   0.979480     0.980066      0.980273
gradient_mae_mean                   0.021740   0.021374     0.021038      0.021052
lesion_mae_mean                     0.104034   0.115015     0.105284      0.105727
nonlesion_mae_mean                  0.040709   0.039477     0.037926      0.038358
lesion_contrast_preservation_ratio  1.065401   0.712672     0.670705      0.679835
```

Interpretation:

```text
The lesion-aware Step8 finetune is a real improvement over the plain bc32 Step8
for lesion MAE, and it improves global MAE/RMSE/SSIM versus both old bc24 and
plain bc32 on the shared first 4 subjects.

However, lesion contrast preservation is still worse than old bc24. The model
still smooths fine texture and does not fully preserve lesion contrast. This is
not yet a definitive lesion-fidelity breakthrough.

Between the two finetuned checkpoints, best_lesion.pt is the better candidate
for the next stage because it has lower lesion MAE and better SSIM/RMSE in the
checkpoint-specific 8-pair evaluation, with only a small MAE/non-lesion tradeoff.
```

Current decision:

```text
Preferred Step8 bc32 candidate:
code/step_8_3d_vae/outputs/step8_bc32_lc8_lesion_ft120ep_bs4/checkpoints/best_lesion.pt

This is good enough to test Step14B bc32 warm-start, but the next Step14B should
keep strong lesion/high-frequency objectives because Step8 still under-preserves
lesion contrast.
```

---

## 2026-07-02 Update: Step 8 next improvement target - lesion contrast

Current bottleneck:

```text
The lesion-aware Step8 finetune improved global reconstruction and reduced
lesion MAE versus plain bc32, but lesion contrast preservation is still poor
relative to old bc24.
```

Key comparison on shared first 4 subjects:

```text
metric                              old_bc24   plain_bc32   lesion_best_lesion
lesion_mae_mean                     0.104034   0.115015     0.105727
lesion_contrast_preservation_ratio  1.065401   0.712672     0.679835
```

Conclusion:

```text
The next Step8 experiment should not only increase lesion L1 weight. It should
directly optimize lesion-vs-local-shell contrast preservation.
```

Implemented in:

```text
code/step_8_3d_vae/train_3d_vae.py
```

New optional arguments:

```text
--lesion-contrast-loss-weight
--reconstruction-latent-source sample
--reconstruction-latent-source mu
```

Notes:

```text
lesion_contrast_loss compares lesion mean minus local-shell mean between target
and reconstruction. It is designed to address the exact metric that remains
weak after lesion-aware Step8.

Using reconstruction_latent_source=mu makes Step8 reconstruction deterministic
and better aligned with downstream latent export / diffusion usage.
```

---

## 2026-07-18 Update: Step 8 bc32 contrast finetune evaluated

Finished run:

```text
code/step_8_3d_vae/outputs/step8_bc32_lc8_contrast_ft80ep_bs4
```

Note:

```text
The run name says bs4, but run_config records batch_size: 6.
```

Configuration:

```text
warm_start_checkpoint: step8_bc32_lc8_lesion_ft120ep_bs4/checkpoints/best_lesion.pt
epochs: 80
base_channels: 32
latent_channels: 8
learning_rate: 1e-5
kl_weight: 1e-4
lesion_loss_weight: 4.0
foreground_loss_weight: 0.5
gradient_loss_weight: 0.5
high_frequency_loss_weight: 0.25
lesion_boundary_loss_weight: 0.1
lesion_contrast_loss_weight: 0.5
reconstruction_latent_source: mu
```

Training checkpoint summary:

```text
best.pt: epoch 31, val_loss 0.083540, val_lesion_l1 0.078305, val_lesion_contrast_l1 0.043784
best_lesion.pt: epoch 39, val_loss 0.084563, val_lesion_l1 0.076056, val_lesion_contrast_l1 0.047683
best contrast epoch by history: epoch 3, val_lesion_contrast_l1 0.042200, not saved as a separate checkpoint
final_epoch: 80, val_loss 0.088624, val_lesion_l1 0.077954, val_lesion_contrast_l1 0.055547
```

Checkpoint-specific evaluations were generated by re-decoding the same validation
cases from each checkpoint:

```text
code/step_8_3d_vae/outputs/step8_bc32_lc8_contrast_ft80ep_bs4_best_ckpt_eval/evaluation
code/step_8_3d_vae/outputs/step8_bc32_lc8_contrast_ft80ep_bs4_best_lesion_ckpt_eval/evaluation
```

Overall 8-pair checkpoint evaluation:

```text
metric                              contrast_best.pt   contrast_best_lesion.pt
mae_mean                            0.035242           0.034773
rmse_mean                           0.091347           0.090519
ssim3d_global_mean                  0.984224           0.984545
gradient_mae_mean                   0.018772           0.018691
lesion_mae_mean                     0.122829           0.122655
nonlesion_mae_mean                  0.034053           0.033609
lesion_contrast_preservation_ratio  0.766250           0.738551
```

Fair comparison on the shared first 4 subjects:

```text
metric                              old_bc24   plain_bc32   lesion_ft_best_lesion   contrast_best   contrast_best_lesion
mae_mean                            0.044136   0.041961     0.040659                0.042265        0.041701
rmse_mean                           0.105341   0.101866     0.098967                0.100268        0.099249
ssim3d_global_mean                  0.978309   0.979480     0.980273                0.979896        0.980344
gradient_mae_mean                   0.021740   0.021374     0.021052                0.021217        0.021119
lesion_mae_mean                     0.104034   0.115015     0.105727                0.103980        0.103670
nonlesion_mae_mean                  0.040709   0.039477     0.038358                0.039997        0.039473
lesion_contrast_preservation_ratio  1.065401   0.712672     0.679835                0.743167        0.721569
```

Interpretation:

```text
The contrast finetune is a partial success. It improves lesion MAE versus the
previous lesion-aware finetune and brings shared-case lesion MAE to about the
old bc24 level or slightly better.

It also improves lesion contrast preservation versus the previous lesion-aware
finetune, especially for contrast_best.pt, but it still does not recover the old
bc24 contrast ratio. The reconstructions remain visually smooth.

contrast_best_lesion.pt is the more balanced checkpoint: better MAE/RMSE/SSIM
and slightly better lesion MAE. contrast_best.pt is the contrast-ratio
alternative if that metric is prioritized above global reconstruction.
```

Current decision:

```text
Preferred Step8 checkpoint for Step14B bc32 warm-start:
code/step_8_3d_vae/outputs/step8_bc32_lc8_contrast_ft80ep_bs4/checkpoints/best_lesion.pt

Keep contrast_best.pt as a secondary candidate if the next experiment strictly
targets lesion contrast preservation.
```

Final Step8 selection for next stage:

```text
Primary checkpoint:
code/step_8_3d_vae/outputs/step8_bc32_lc8_contrast_ft80ep_bs4/checkpoints/best_lesion.pt

Reason:
It is the best balanced Step8 candidate across global reconstruction and lesion
fidelity. On the 8-pair checkpoint-specific evaluation it has the lowest lesion
MAE among the bc32 candidates and the best SSIM. On the shared first 4 subjects
it also has the best lesion MAE and best SSIM.

Secondary checkpoint:
code/step_8_3d_vae/outputs/step8_bc32_lc8_contrast_ft80ep_bs4/checkpoints/best.pt

Reason:
It has the best lesion contrast preservation ratio among the bc32 candidates,
but slightly worse global reconstruction and lesion MAE than best_lesion.pt.
```

## 2026-07-24 最新主线与外部增强分支状态

当前服务器正在运行 Step16C Stage2 第二个正式 seed：

```text
run_name      = step16c_stage2_qres64_bc40_seed20260727
base_channels = 40
seed          = 20260727
epochs        = 400
patience      = 20
effective batch = 4 (physical batch 1, accumulation 4)
test_used     = false
```

截图中的 deterministic CUDA warning 来自 `warn_only=True`，当前 epoch 已正常开始，不是训练失败。该 seed 训练完成后仍须执行固定 validation sampling、独立 numeric audit、10 例三视图人工 gate 和 Stage2 双 seed promotion；promotion 前不得访问 16 例 test。promotion 后才注册并执行一次性 final-test，随后生成仅来自 56 例 train 的正式合成训练集，完成一致性/近复制/provenance QC，重跑 Step18 多 seed 下游分割并进行病例级统计、置信区间和论文整理。

外部 dHCP/FeTA 增强 Phase A 代码已完成，独立目录为：

```text
code/ultra/19_external_anatomy_pretraining/
```

Phase A 固定 128^3，只检验外部 T2 解剖预训练是否改善 BONBID ADC validation 重建。模型采用 domain-specific stem/head 和 shared anatomical bottleneck；dHCP/FeTA 的不一致标签先只映射为 `mask > 0` 二值 anatomical support，外部 T2 不作为 ADC 强度监督。BONBID 16 例 test 在 manifest 中被锁定且训练/评估加载器硬拒绝 test。

本地已完成 Python 语法、模型前向/反向、真实 NIfTI 加载及 540 例全 SHA256 数据审计：`status=PASS`、`errors=[]`、精确重复图像组为 0；BONBID 为 56/10/16，dHCP 为 340/38，FeTA 为 72/8。服务器仍须重新运行 `HASH_MODE=full` 正式审计，再按 `README_ZH.md` 依次完成 smoke、外部预训练、scratch/transfer 两臂、第一 seed 配对 gate、第二 seed 配对 gate 和双 seed promotion。

最终课题目标保持为早产儿脑 MRI 正常/病灶双状态条件生成。现有 BONBID 病灶 ADC 与 dHCP/FeTA 正常 T2w 不能直接作为同一个 lesion-state 二分类训练，否则病灶、模态和数据域混杂。严格证明同一 ADC 域内 `lesion_state=0/1` 切换仍优先需要同协议无病灶 ADC 对照；在此之前，正常解剖生成与 ADC 病灶生成必须分别验证并谨慎表述。

### 2026-07-25 Step16C Stage2第二正式seed训练结果

`step16c_stage2_qres64_bc40_seed20260727`已完成400 epoch，best epoch为400，固定mixed validation score为`0.28234114330261945`，best checkpoint SHA256为`D9CC521F229B42DB390A79DACCEFB26E35EFC24DE0171EF73812D91F9104C7FD`。模型权重、EMA和完整history均无NaN/Inf，`test_used=false`。除随机seed外，其合同、输入哈希、实现哈希和模型配置与seed20260726完全一致；第二seed分数比第一seed的`0.28527840580791236`低约1.03%。这只证明训练和固定去噪选择指标合格，生成质量仍须固定validation sampling、numeric audit和人工三视图gate确认。

本地下载副本中的`epoch_0100.pt`和`epoch_0200.pt`为0字节，判断为同步/下载归档问题；已验证`best.pt`、`latest.pt`和`epoch_0400.pt`完整且哈希一致，因此不阻止使用best checkpoint进行下一步，但两个中间checkpoint应从服务器重新核对或下载。当前仍不得访问test、运行双seed promotion或进入Step18。

### 2026-07-25 Step16C Stage2第二seed固定采样结果

`step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0`已完成固定validation采样。10例全部为冻结validation受试者；每例包含2个oracle residual、4个end-to-end low+residual和1个lesion-null residual反事实。采样严格使用DDIM100、CFG1.0、FP32、固定oracle/e2e seeds及预注册实现。payload SHA256为`309DF391BFECDCA43963505AA2D1AFB34CB1B9D5D4B7B46B76B777265C010371`，绑定checkpoint SHA256为`D9CC521F229B42DB390A79DACCEFB26E35EFC24DE0171EF73812D91F9104C7FD`。

所有low、residual和condition张量均有限；重新计算的Q约束最大误差为`4.954636096954346e-07 < 1e-6`。输入证据链和三个实现哈希与checkpoint/payload完全一致，`test_used=false`。当前状态只授权独立numeric audit，不代表生成质量PASS；audit及人工三视图gate前仍禁止promotion和test。

### 2026-07-25 Step16C Stage2第二seed audit与视觉结论

第二seed独立audit为`NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW`，`flags=[]`且21/21检查全部通过。oracle/end-to-end manifold fraction均为1.0；end-to-end多样性中位数0.843489；condition响应中位数7.904812且10例中8例病灶区响应强于非病灶support区；end-to-end梯度中位数0.026927接近true-full 0.026286；support soft Dice中位数0.624999。未计算随机生成到真实病例的paired误差，test未使用。

Codex已逐例复核10例轴位、冠状位和矢状位montage。oracle和end-to-end均保持连续脑轮廓及跨视图形态，Qres恢复了low-only缺失的边界和纹理；未见空脑、断裂、明显脑外高亮、棋盘格/条纹或结构塌缩。109、178和336存在较弥散纹理/较粗局部解剖，作为low16和随机生成不确定性的剩余风险记录，但不构成系统性失败。与第一seed的manifold、condition response、梯度、support和多样性指标高度一致，Codex支持第二seed视觉PASS。

当前仍需用户以真实reviewer身份运行`run_stage2_record_gate.sh`生成并绑定`STAGE2_VISUAL_GATE.json`。正式gate文件尚未生成前不得运行双seedpromotion；promotion后仍须先冻结一次性final-test协议，不能直接访问test。

### 2026-07-25 Step16C Stage2第二seed正式gate完成

第二seed的`STAGE2_VISUAL_GATE.json`已生成并完成哈希复核：`status=PASS`、`manual_decision=true`、`stage2_seed_validated=true`，SHA256为`55B80E9AE18E1ED976F175D9896252D887FFD70AD1C0F18CFABFC33F848370BB`。它精确绑定seed20260727的checkpoint、固定sample payload、numeric audit和三张montage，NOTE记录了完整正面证据及109/178/336剩余纹理风险，`test_access_authorized=false`且`test_used=false`。

Stage2两个预注册正式seed现在均已通过独立numeric和人工视觉gate；输入证据、训练实现与validation实现完全一致。已授权运行双seed promotion，按预注册较低mixed score规则预期选择seed20260727。Promotion仍不会开放test；其后必须先注册不可变的一次性final-test协议。

### 2026-07-25 Step16C Stage2双seed promotion结果

`STAGE2_TWO_SEED_PROMOTION.json`已正式PASS，SHA256为`813D9D6BB2C9D36797EFB24D558A0C38D4005F03E4CC0E2B5B4640A515B9670F`。它绑定两个正式PASS gate及两个独立checkpoint，按预注册较低mixed validation score规则选择`base_channels=40, seed=20260727`，选中checkpoint SHA256为`D9CC521F229B42DB390A79DACCEFB26E35EFC24DE0171EF73812D91F9104C7FD`。没有使用test进行模型或seed选择。

当前`stage2_validation_complete=true`，但`final_test_protocol_registration_required=true`、`test_access_authorized=false`、`test_used=false`。仓库目前没有独立的一次性final-test注册、采样、audit和视觉gate实现，因此不能复用validation脚本或手工切换split。下一开发阶段是先补齐并审查不可变final-test协议代码；完成注册前继续锁定16例test、正式合成集导出和Step18。

### 2026-07-25 Step16C 一次性 final-test 实现完成

已新增独立的 `register_stage2_final_test_protocol.py`、`sample_stage2_final_test.py`、`audit_stage2_final_test.py`、`record_stage2_final_test_gate.py`、公共 immutable contract、四个 Bash 入口和 `FINAL_TEST_README_ZH.md`。注册入口只读取元数据 CSV，不打开 test latent/NIfTI；采样入口先校验 promotion、Stage1 双 checkpoint、晋级 Stage2 checkpoint、autoencoder、manifest、实现哈希和固定输出路径，然后写 `EXECUTION_STARTED.json`，此后才一次性解封 16 例 test。

已冻结 Stage1 DDIM100/CFG1.5/FP32、Stage2 DDIM100/CFG1.0/FP32、新 test seeds `20261001..20261004`、每病例 2 个 oracle、4 个 end-to-end 和 1 个 lesion-null 样本。numeric audit 使用 seed20260727 validation 预注册的 manifold、near-copy、diversity、condition-response、gradient 和 support 阈值，禁止随机生成到真实 test 病例的 paired MAE/PSNR/SSIM。代码已通过 `py_compile` 和 `mypy`（0 issues）；不接触 test latent/NIfTI 的注册 dry-run 已验证 82 行元数据、56/10/16 split、16例test manifest、全部既有哈希及重复注册拒绝逻辑。本地尚未生成正式 final_test 协议或输出，尚未访问 test。

服务器下一步严格顺序为：`run_stage2_final_test_register.sh` → 先复核协议/16例 manifest → `run_stage2_final_test_sample.sh`（仅一次）→ `run_stage2_final_test_audit.sh` → 检查三张 montage → `run_stage2_final_test_record_gate.sh` 记录唯一 PASS/FAIL。最终 gate 完成前仍禁止正式合成集导出和 Step18。

### 2026-07-25 Step16C 一次性 final test numeric PASS

正式16例test已完成唯一一次采样和独立审计，payload SHA256为`1E9F2DD069262E60CA3AD86ECC53735B2EBEA1915C4D3A996E3A5C098CE79D52`，状态为`NUMERIC_PASS_REQUIRES_FINAL_VISUAL_REVIEW`、`flags=[]`、19/19 checks true。Oracle/end-to-end manifold fraction均为1.0，最近训练残差距离1.1637远高于近复制下限0.02515，多样性0.7692位于冻结区间，16/16病灶病例counterfactual响应均大于1，中位数8.5222。End-to-end gradient中位数0.02434、support MAE中位数0.25077、support Dice中位数0.60859，own-condition support MAE优于shifted condition。

三视图逐病例复核未见空脑、断裂、严重脑外泄漏、棋盘格/条纹或系统性结构坍缩；Qres稳定改善low-only块状平滑。077、125、306、415、449保留局部纹理偏弥散/亮度粗糙风险，病例306条件响应比1.034最接近边界，但均不触发冻结门控。Codex支持最终人工PASS；当前尚无`STAGE2_FINAL_TEST_GATE.json`，下一步只记录一次人工结论，不得重跑test或回调参数。

### 2026-07-25 Step16C 一次性 final test 正式 PASS

`STAGE2_FINAL_TEST_GATE.json`已正式生成：`status=PASS`、`final_test_complete=true`、`final_test_passed=true`、`rerun_authorized=false`、`test_driven_retuning_authorized=false`，SHA256为`76B09FE2809EFA22696AB89C232A6DA293AABD941944A43BA2DAC1BAE6547B51`。Gate绑定protocol、numeric audit和三张montage哈希且全部实测一致，NOTE为正确UTF-8中文。Step16C主线至此正式完成并锁定，禁止再访问test进行模型选择或参数回调。

下一阶段为正式合成训练集导出与QC：只允许使用固定56例train作为条件/provenance源，val/test完全排除；冻结生成seed、checkpoint、代码哈希和manifest，完成有病灶及lesion-null样本的finite、Q约束、support/病灶一致性、近复制、多样性和三视图QC。合成集门控通过后才进入Step18多seed下游分割增益实验。

### 2026-07-25 Step16D 正式合成导出与 Step18 接入实现完成

已新增`code/ultra/16d_formal_synthetic_export/`。它在 Step16C final-test 正式 PASS 后执行独立的
train-only 正式导出，不修改任何 Step14D/Step16C 模型，也不重新访问 final test。正式协议只允许固定
56 个 train 条件；10 个 validation 和 16 个 test 均禁止作为生成、QC 筛选或训练增强来源。

设计固定为两个晋级 Stage1 checkpoint 各生成一个变体，晋级 Stage2 bc40 checkpoint 负责 Q-residual；
每个 train source 同时生成 lesion-conditioned 和 lesion-null，两个分支共享随机噪声。总数为
`56 x 2 x 2 = 224`。主 Step18 只使用通过数值和人工 gate 的 112 个 lesion-conditioned 候选；
lesion-null 用于证明无病灶状态生成与条件响应，不进入主分割增强，防止标签比例混杂。

代码包含不可变协议、生成回执、latent/NIfTI manifest、逐样本 QC、low/residual 双层近复制检查、
Q/low 代数约束、分布/多样性、paired condition response、support/梯度/强度/标签/几何检查、56 来源
覆盖、21 页全量三视图人工 gate，以及带 SHA256 和 provenance 强制校验的 Step18 `step16c` loader。
formal gate 前所有样本`qc_pass=0`，不能误进入 Step18。

本地已通过 Python 静态编译、真实冻结 payload 协议注册 smoke、两个 Stage1+一个 Stage2+autoencoder
严格模型加载和 Step18 7 项单元测试。正式 224 样本尚未在服务器生成，不能把“代码完成”写成“实验
完成”。服务器运行顺序与完整命令见`code/ultra/16d_formal_synthetic_export/README_ZH.md`。

当前主线完成度约80%–85%：Step14D 和 Step16C 最终生成质量结论已完成；剩余关键证据为 Step16D
正式合成集 QC PASS、Step18 五组（三个 seed）真实 test 下游比较、统计汇总与论文结论。只有 Step18
显示相对 real-only 的稳定增益后，才能声称生成学习改善了下游分割；若无显著增益，应如实报告“生成
质量通过但尚未证明当前样本规模下的下游收益”。

### 2026-07-25 Step16D 正式生成完成与 audit 中断恢复

服务器已完成 Step16D 协议注册和 224 个正式 train-only 样本生成，生成输出有效且无需重跑。首次
独立 audit 在生成三视图 montage 时被人工 `Ctrl+C` 中断；Pillow deprecation warning 不是错误。
由于审计的 summary、最终 QC 和状态文件只在全部 21 张 montage 完成后写入，当前残留目录属于部分
派生产物，不是 numeric FAIL。确认 formal gate、audit summary 和 audit status 均不存在后，只删除
`evaluation/step16d_formal_train56_v1_gate`并重跑 audit；禁止删除 protocol 和
`outputs/step16d_formal_train56_v1`。恢复命令已记录在 Step16D `README_ZH.md`。

### 2026-07-25 Step16D 正式合成集门控 PASS 与 Step18 smoke 修正

服务器已完成 Step16D 独立审计：`flags=[]`、26/26 检查全部通过、224/224 个正式 train-only 样本通过
数值 QC。样本固定为 112 个 lesion-conditioned 和 112 个 lesion-null，覆盖全部 56 个训练来源；
validation/test 来源为 0。残差和 low 的 lesion/null manifold fraction 均为 1.0，残差/low 最近训练距离
下限分别为 0.659494/0.143301，lesion 变体多样性中位数 0.783924；配对条件响应中位数 14.081882，
109/112 对的响应比大于 1。lesion/null 图像梯度中位数为 0.026987/0.026803，support MAE 中位数为
0.228483/0.226331，support Dice 中位数为 0.669273/0.669477。

全部 sagittal/coronal/axial 21 页 montage 已人工复核，未见空脑、断裂、棋盘格/条纹、严重泄漏或系统性
塌缩。病例 105 variant1 响应比 0.524、病例 305 两变体 0.921/0.849，作为局部剩余风险保留，但不违反
冻结的全局门控。服务器正式人工 gate 已记录 `PASS`，随后成功构建
`code/ultra/18_downstream_validation/datasets/step18_step16c_final`。

第一次 Step18 smoke 仅因命令缺少固定参考组而在训练前退出：使用
`EXPERIMENT_GROUPS=step16c` 会触发 `Reference group is missing: real_only`。这不是数据或模型失败，也没有
开始训练。正确命令必须使用 `EXPERIMENT_GROUPS=real_only,step16c`；README 已修正。Smoke 成功后运行
`bash code/ultra/16d_formal_synthetic_export/run_step18_primary.sh`，完成五组乘三个 seeds 的正式下游验证。
主分割增强只允许 lesion-conditioned 样本，lesion-null 不进入主组。

本地证据副本尚未完全同步：本地 `generated_qc.csv` 仍是 gate 前版本，预期最终 SHA256 为
`D53597B8D6A225FEE0A3D0BC5A8C39C108F1EA9D64D0AC81468FC3D3B551C252`；还需从服务器下载最终
`FORMAL_SYNTHETIC_GATE.json` 和 `datasets/step18_step16c_final/`。当前主线约完成 85%–90%；剩余核心
证据是 Step18 正式五组三 seed 训练、真实 test 病例级结果、配对统计/置信区间和论文结论。

### 2026-07-25 Step18 smoke PASS，正式主实验开始授权

`step18_step16c_smoke` 已完成 real_only 和 step16c 两组完整训练/评估链。实验合同
`passed=true`、`errors=[]`，reference 为 real_only，held-out 共 26 行；real_only 为 56/10/16，step16c
为 84/10/16，并精确包含 28 个 QC 合格 lesion-conditioned synthetic train。两组均使用 batch 4、
base channels 8、每 epoch 64 steps、seed 20260718 完成 2 epoch，history 无非有限值，checkpoint、每病例
test metrics 和最终汇总文件齐全。

Smoke 仅证明工程链通过；其 real_only/step16c test Dice 0.22686/0.21855 来自 2 epoch 欠训练模型，不是
效用结论，不允许用于超参数选择。现已授权运行
`bash code/ultra/16d_formal_synthetic_export/run_step18_primary.sh`，以独立 run
`step18_primary_step16c_final` 完成五组乘三个 seeds 的冻结正式比较。不得观察中间 test 结果后改变训练
预算、丢弃 seed 或回调生成模型。

### 2026-07-25 Step18 缺失 Step13 manifest，正式训练启动前修复

正式五组封装在训练前被合同检查拒绝：`step13` 不在 `step18_step16c_final` 的 manifest index 中，可用组
只有 real_only、traditional、copy_paste、step16c。根因是 Step16D manifest 封装漏传已冻结的 Step13
正式配置 `datasets/generated/step18_train_conditions_final/sampling_config.json`；不是生成模型、数据内容或
GPU 错误。正式 `step18_primary_step16c_final` 没有开始任何组，因此无结果污染。

本地已修复构建链：固定传入 Step13 配置、增加五个必需主组的构建期校验，并增加缺少 Step13 时必须
失败的单元测试。服务器必须重新构建同名 manifest，核对五组及四个增强组各 28 个 synthetic train、
leakage `passed=true/errors=[]`，再以新 run `step18_step16c_smoke_all5` 完成五组 2 epoch smoke。此前仅
real_only+step16c 的 smoke 仍可证明二者工程链正常，但不足以授权五组正式比较。五组 smoke 完整通过前
暂停 `run_step18_primary.sh`；冻结模型、subject split、seed、训练预算和评价合同均不改变。

### 2026-07-25 Step18 修正版 manifest 下载复核仍缺 Step13

下载的 `step18_step16c_final` 仍仅含 real_only、traditional、copy_paste、step16c；step13 缺失且
`candidate_audit.step13.available=0/matched_selected=0`。现有四组均保持 56/10/16 或 84/10/16，三个增强
组各 28 个 synthetic train，leakage 为 `passed=true/errors=[]`，但该结果不满足预注册五组比较合同，
不得运行正式训练。

本地 Step13 冻结源实际完整，含 56 张 MRI 和 56/56 QC PASS，故判断服务器仍未同步完整修复链。
必须同步并校验 Step16D 构建 wrapper、通用 Step18 Bash wrapper、Python manifest 构建器三个文件；最新版
Python SHA256 为 `F2F7E9513A2AA34BE73633730D37B940C0DA2983ACBD87A2E3A0F73AF2415A4C`。重建后
必须出现 step13 available=56、matched_selected=28 和五个主 manifest，才允许五组 smoke。

### 2026-07-25 Step13 manifest 已恢复，五组 smoke 路径名待修正

服务器最新版构建结果已恢复 Step13：available/selected/matched 为 56/56/28，Step16C 为 112/56/28，
四个增强组 matched synthetic count 均为 28，审计 `errors=[]`。缺失 Step13 的代码同步问题至此解决。
第一次五组 smoke 使用了不存在的 `MANIFEST_RUN=step18_step16c_final-last`，因此在读取 manifest index 前
退出，没有启动训练。实际目录为 `step18_step16c_final`；修正该环境变量后即可运行五组 smoke，正式
训练仍需等待五组全部 `[done]`。

### 2026-07-25 Step18 五组 smoke PASS，正式训练授权

`step18_step16c_smoke_all5` 五组均已完成。合同 `passed=true/errors=[]`，synthetic train 为
real_only=0、traditional/copy_paste/step13/step16c=28，五组共享同一 26 行 held-out 和相同 16 例 test
subject 集。每组按 2 epoch、batch 4、channels 8、64 steps/epoch 运行，history 中训练/验证数值均有限，
checkpoint、16例 metrics、report 和全局统计汇总完整。该 smoke 只证明五组正式工程链，不解释 2 epoch
Dice，也不允许据此选择模型。

正式 `step18_primary_step16c_final` 输出目录尚未创建，现授权一次性运行五组乘三个 seeds 的固定主训练：
`bash code/ultra/16d_formal_synthetic_export/run_step18_primary.sh`。运行期间不得以中间 test 指标改变
参数或舍弃 seed；待 15 次训练全部结束后统一进行病例级配对统计和结论。

### 2026-07-27 Step18 正式五组三 seed 结果与主效用结论

`step18_primary_step16c_final` 15/15 次训练已完成，合同 `passed=true/errors=[]`，五组均使用相同真实
56/10/16 split、三个固定 seeds 和相同训练预算；四个增强组各加入28个 synthetic train。全部 history
有限、checkpoint/16例 metrics齐全，early stopping正常。

三 seed 病例内平均后，real-only/traditional/copy-paste/step13/step16c 的 Dice 分别为
0.3108/0.3100/0.2871/0.2655/0.3083。Step16C 对 real-only 的 Dice 差为 -0.00249，95% CI
[-0.04135,0.03563]，Holm p=1.0，无增益；recall 差 -0.14027（Holm p=0.00140）和小病灶 recall
差 -0.15001（Holm p=0.03909）均显著下降。Precision +0.05465、HD95 -1.17083 方向改善但校正后不显著。
预测体积中位真值比从5.388降至2.446，表明 Step16C 更保守、减少过分割，但以漏检为代价。

因此主线结论为：高分辨率条件生成和正式合成集质量已经通过，但当前28例合成增强未证明真实 test Dice
收益，且 recall 存在显著代价；不能宣称生成学习已改善分割。当前汇总仍需补齐预设的 Step16C 对
traditional/copy-paste/Step13 直接配对统计、冻结结果哈希和论文图表/局限性。任何进一步改进必须注册为
独立新分支，禁止依据本次 test 回调锁定主线。主线完成度约92%–95%。

### 2026-07-27 Step18 主线闭合 finalizer 实现完成，证据同步待完成

新增只读 finalizer，验证15次 run、统一训练合同、early stopping、有限 history、相同16例 test、五组
manifest、Step16D formal gate及其 protocol/audit/sampling/latent/QC/21页 montage 哈希；生成 Step16C 对
traditional/copy-paste/Step13 的18项预设直接比较、Holm校正、seed/病例表、论文图、证据清单和最终中文
结论。代码通过语法检查及9/9核心测试。

本地首次执行按预期失败，因为同步的 manifest 仍是早期缺 Step13 版本，且缺最终 formal gate、QC仍是
门控前旧副本。必须从服务器同步完整 `datasets/step18_step16c_final/`、
`FORMAL_SYNTHETIC_GATE.json`、最终 `generated_qc.csv` 后重跑。只有输出状态
`PASS_MAINLINE_CLOSED` 才表示路线一闭合；当前仍为等待证据同步，不是统计或模型失败。

### 2026-07-27 Step18 路线一正式闭合：PASS_MAINLINE_CLOSED

服务器最终证据已完整同步并通过哈希绑定：Step18 五个正式主组 manifest 完整，Step13 为 84/10/16 且含 28 个 synthetic train；Step16D formal gate 为 `PASS`，最终 `generated_qc.csv` 与 `formal_synthetic_latents.pt` 的 SHA256 均与 gate/audit 登记值一致。只读 finalizer 已复核五组乘三 seed 共 15/15 次训练、240 行病例级结果、相同 16 例 test、训练合同、early stopping、有限 history、checkpoint、泄漏审计及 131 个证据文件。

最终状态文件为：

```text
PASS_MAINLINE_CLOSED
STEP18_FINAL_CLOSURE_SHA256=7F3C083A688CC451DF182363AAF136B62475F65D5CB8A1BFCF06A8236E934741
```

锁定的确认性结论保持不变：Step16C/real-only Dice 为 0.3083/0.3108，差值 -0.00249，95% CI [-0.04135, 0.03563]，Holm p=1.0；Recall 差 -0.14027（Holm p=0.00140），小病灶 Recall 差 -0.15001（Holm p=0.03909）。因此高分辨率条件生成链和正式合成集质量通过，但当前 28 个 Step16C 合成样本没有改善真实 test Dice，并显著降低 recall。

预设补充直接比较已经补齐：Step16C 相对 traditional、copy-paste、Step13 的 Dice 差分别为 -0.0017、+0.0213、+0.0429；对应补充检验家族 Holm p 为 1.0、1.0、0.7097，均无显著优势。病例差值表、seed 汇总、论文主表、forest plot、中文结论和全证据 SHA256 均位于 `code/ultra/18_downstream_validation/evaluation/step18_primary_step16c_final_closure/`。

路线一至此按预注册范围 100% 闭合。该结论是“生成质量 PASS、当前下游增益假设未获支持”，不是模型失败，也不能改写为分割增益成功。当前 16 例 test 已用于锁定结论，禁止据此回调主线模型、阈值或合成样本筛选。dHCP/FeTA 外部数据预训练及小病灶增强只能作为独立新分支注册，并使用新的独立确认性测试队列。

### 2026-07-28 Step20 生成参数评估与全新配对 MRI 导出分支注册完成

在不修改路线一冻结结论的前提下，新增 `code/ultra/20_generation_parameter_evaluation/`。该分支只扫描推理期 Stage1/Stage2 DDIM steps 和 classifier-free guidance，不改变 checkpoint、autoencoder、训练超参数、预处理或 FP32 合同，也不读取 Step18 的 16 例 test 或下游指标。正式设计包含 13 个候选、8 个按病灶体积分层选择的 train-only 条件、两个晋级 Stage1 checkpoint 和有病灶/无病灶配对噪声，共评估 416 个解码样本；每个候选均检查 Q/low 代数约束、manifold、记忆化、多样性、通道统计、条件响应、梯度、support 和三视图。

参数研究协议已经本地正式注册：

```text
protocol: code/ultra/20_generation_parameter_evaluation/protocol/STEP20_PARAMETER_STUDY.json
SHA256: 1A00D5D56B6041A49E7DDCFD94D15BCFB01748080CBBB9F72BD12397C3F1E657
screen subjects: 309,263,348,439,174,438,456,305
```

全部 7 个实现文件已由协议哈希绑定，`py_compile` 通过，核心测试 5/5 PASS，六个 CLI 均可正常导入。参数研究不会自动宣布最佳配置；只有 `numeric_pass=1` 且全部 39 张候选三视图人工复核通过的候选才能记录参数 gate。若无明确质量优势，保留已验证 baseline：Stage1 DDIM100/CFG1.5，Stage2 DDIM100/CFG1.0。

参数 gate PASS 后将使用与 Step16D 和参数筛查均不重叠的新 seed 导出 224 张 MRI：112 张 lesion-conditioned 和 112 张 lesion-null。有病灶分支同步导出其条件二值 mask；该标注是生成条件，不是模型预测或新生成的病灶几何。无病灶分支同步导出全零 mask。新数据必须再通过独立数值审计、21 页全量三视图人工门控和 `FINAL_DATASET_MANIFEST.csv` 全部 `qc_pass=1` 才可使用。完整顺序见 Step20 `README_ZH.md`；服务器下一步先上传整个 Step20 目录，再运行 `bash code/ultra/20_generation_parameter_evaluation/run_parameter_study.sh`。

### 2026-07-29 Step20 正式参数研究完成，建议保留 baseline

`step20_parameter_study_v1` 已完整运行结束，状态为
`NUMERIC_COMPLETE_REQUIRES_MANUAL_PARAMETER_SELECTION`。协议 SHA256 与注册值
`1A00D5D56B6041A49E7DDCFD94D15BCFB01748080CBBB9F72BD12397C3F1E657` 一致；运行回执登记的
summary、样本指标和候选汇总三个文件均通过 SHA256 复核，`test_used=false`。13 个候选各有 32 行，
合计 416 行样本级指标，完整覆盖 8 个固定 train-only 条件、2 个 Stage1 checkpoint 和
lesion-conditioned/lesion-null 两个分支；无失败样本。13/13 候选全部通过预注册的 20 项数值检查，
39/39 张 axial/coronal/sagittal montage 完整并已逐张复核。

参数差异主要表现为 Stage2 guidance 改变细节强度。DDIM 50、100、200 步之间未见稳定且可重复的视觉
质量提升，200 步没有形成足以抵消额外采样开销的优势。Stage2 CFG 0.5 及联合低 guidance 整体更柔散；
其中 `joint_guidance_low` 的 subject 174 `null v1` 在三个平面均出现明显结构漂移，虽仍通过宽范围数值
安全门槛，但不宜晋级。Stage2 CFG 1.5 略提高梯度和局部对比度，同时降低多样性，视觉上没有稳定优于
baseline；其余候选与 baseline 的差异也不足以构成明确质量优势。

依据预注册的“无清楚优势则保留 baseline”规则，建议选择 `baseline`：Stage1 DDIM100/CFG1.5，Stage2
DDIM100/CFG1.0。该结论只用于 train-only 推理参数选择，不读取 Step18 test 或任何下游分割指标，也不
改变路线一的冻结结论。当前尚未写入 `PARAMETER_SELECTION_GATE.json`；下一步由真实 reviewer 在服务器
记录 baseline PASS gate，随后运行 `run_export_new_set.sh` 导出 224 张全新随机 realization，再进行独立
数值审计、21 页全量三视图复核和最终数据集 gate。

### 2026-07-29 Step20 全新 224 张配对 MRI 导出完成，等待独立审计

服务器导出的 `outputs/step20_new_synthetic_v1` 已同步到本地并完成只读完整性复核。导出状态为
`NEW_SYNTHETIC_EXPORT_COMPLETE_REQUIRES_QC`，采样配置准确锁定晋级的 `baseline`：Stage1
DDIM100/CFG1.5、Stage2 DDIM100/CFG1.0。数据共覆盖 56 个 train-only 来源，每个来源严格包含两个
variant 和 lesion-conditioned/lesion-null 两个分支，共 224 张 MRI：112 张有病灶条件生成和 112 张
反事实无病灶生成。Stage1 新采样 seed 为 20263001/20263002，Stage2 为 20264001/20264002；224 行
均为 `source_split=train`、`test_used=false`。

`dataset_manifest.csv` 和 `dataset_qc.csv` 均为 224 行；224 个 sample ID、图像路径均唯一，所有图像文件
和标注文件均存在，逐行 SHA256 复核为 224/224 匹配。112 个有病灶样本的病灶体素数均大于 0，使用
56 个来源条件 mask；112 个 lesion-null 样本病灶体素数均为 0，并统一引用经过哈希绑定的全零 mask。
标注语义全部正确：有病灶 mask 是生成条件而非模型预测，lesion-null mask 是全零标注。

当前 `qc_pass=0`、`PENDING_INDEPENDENT_QC` 是导出后、独立审计前的预期状态，不是失败。正式数值审计
尚未运行，21 页全量三视图也尚未复核，因此这 224 张数据暂不可用于后续实验。本地目前缺服务器生成的
`evaluation/step20_parameter_study_v1/PARAMETER_SELECTION_GATE.json`；虽然导出回执已记录其 SHA256
`601E91830562990C61EEBABB8687FE591DEF44BE2C2104D0BC9FBF87E3EDDFFD`，仍需同步该文件才能在本地形成
完整可重放证据链。服务器下一步运行 `run_audit_new_set.sh`，只有获得
`NUMERIC_PASS_REQUIRES_VISUAL_REVIEW` 后才进入 21 页 montage 人工门控。

### 2026-07-29 Step20 独立数值审计与 21 页三视图复核通过

参数选择 gate 已从服务器补同步，状态为 `PASS`，SHA256 为
`601E91830562990C61EEBABB8687FE591DEF44BE2C2104D0BC9FBF87E3EDDFFD`，所选参数仍为 baseline。新数据集
独立审计状态为 `NUMERIC_PASS_REQUIRES_VISUAL_REVIEW`，`flags=[]`，summary SHA256 为
`4C2AE3A9FFBEB3F0337D62C08CB1EEBF7D3E48B28B99F2A0D96A027561C55F38`。预注册的 23 项数值检查全部
通过，224/224 个样本均为 numeric PASS，56 个 train-only 来源齐全，test 未被使用。

Q 子空间最大绝对误差为 `6.85e-7`，low preservation 最大误差为 `1.43e-6`；lesion/null 的 low 与
residual manifold fraction 四项均为 1.0。lesion 变体多样性中位数为 0.7891，归一化通道标准差为
0.9775/0.9854。条件响应比中位数为 14.6871，110/112 对大于 1。lesion/null 解码梯度中位数分别为
0.02710/0.02702，support MAE 为 0.22824/0.22568，support Dice 为 0.66422/0.67032。

全部 21/21 张 montage 的 axial、coronal、sagittal 页面已逐页复核，覆盖 56 个来源、两个 variant 和
两个分支。未见空脑、断裂、系统性条纹/棋盘格、分支级塌缩或阻断性结构伪影；病灶条件 mask 与生成
响应总体一致，lesion-null 分支整体合理。仍可见既有的各向异性、块状边缘和部分病例偏亮/偏模糊，
但未形成新增的系统性失败。局部风险为 subject 305 的两个 variant 条件响应比分别为 0.9461 和 0.8404，
低于 1，提示条件变化不够局部特异；其图像本身未见崩坏，且总体 98.2% 配对通过响应方向门槛，因此
不阻断预注册全局 gate，但必须作为局限性保留。

当前科学建议为最终数据集 gate `PASS`。尚需由真实 reviewer 在服务器运行
`record_new_dataset_gate.py`，生成 `NEW_SYNTHETIC_SET_GATE.json`、`FINAL_DATASET_MANIFEST.csv`、
`FINAL_DATASET_QC.csv` 和 `FINAL_DATASET_STATUS.txt`。只有 gate 落盘且最终 manifest 恰有 224 行全部
`qc_pass=1` 后，这批 112 张有病灶和 112 张反事实无病灶 MRI 才正式获准用于后续独立研究；该授权不
改变 Step18 已冻结的阴性下游效用结论。

### 2026-07-29 Step20 全新 224 张配对 MRI 数据集最终门控 PASS

Step20 最终数据集 gate 已正式落盘并完成闭合复核。`NEW_SYNTHETIC_SET_GATE.json` 状态为 `PASS`，
`numeric_pass=true`、五项人工审查全部为 true、`downstream_use_authorized=true`、`test_used=false`，gate
SHA256 为 `967FF4CE606D82B031848F6965EBEBE162C37600C5E95ED66C96E15B23DC489D`。该哈希与
`FINAL_DATASET_STATUS.txt` 完全一致；gate 登记的 audit summary、最终 manifest 和最终 QC 三个 SHA256
也均与实际文件一致。

`FINAL_DATASET_MANIFEST.csv` 和 `FINAL_DATASET_QC.csv` 均严格为 224 行、224 个唯一 sample ID。
`numeric_qc_pass=1`、`manual_gate_pass=1`、`qc_pass=1` 和 `status=QC_PASS` 均为 224/224；包含 112 张
lesion-conditioned、112 张 lesion-null，覆盖 56 个 train-only 来源且每个来源恰好四行。224 个图像路径
及标注路径全部存在，test 隔离保持完整。

因此 Step20 在其预注册范围内正式完成，这批新数据现已获准用于后续独立研究。权威使用清单为
`code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv`，
不得改用导出阶段仍为 pending 的 `outputs/.../dataset_manifest.csv`。有病灶标注仍必须表述为生成条件 mask，
不是模型预测；lesion-null 仍是反事实无病灶生成，不等同于真实健康 ADC 队列。subject 305 的局部非特异
响应风险继续保留。Step18 主线及其阴性下游效用结论保持冻结，不因本数据集 PASS 而改变。

### 2026-07-29 Step19A 两种子外部解剖预训练晋级

Step19 外部数据审计、一次固定外部预训练、BONBID scratch/transfer 两种子配对验证及两次人工视觉门均已完成。`STEP19_PHASE_A_TWO_SEED_PROMOTION.json` 状态为 `PROMOTED`，所有证据哈希有效且 `test_used=false`。seed 20260728 的 transfer 相对 scratch 全局 L1/病灶 L1 分别下降 45.8%/49.5%；seed 20260729 分别下降 48.8%/58.4%。因此外部解剖预训练对新生儿 ADC 重建的收益在两个独立微调种子上成立。

Phase B 自编码器按预先冻结的“promoted seed 中 transfer validation lesion-L1 最低”规则选择 seed 20260729；其 lesion-L1 为 `0.017817063909024`，checkpoint SHA256 为 `9A61862DB0BD1ACAEDFC3DBC2E7F4CC3C31D64E088A9683DDB1E3E562B8005B7`。

### 2026-07-29 Step19B 生成集成实现与本地验证完成

新增独立目录 `code/ultra/19b_external_anatomy_generation/`，不修改哈希冻结的 Step16C 实现。集成方案是把 promoted BONBID 权重严格映射到 `HighResAutoencoder`，冻结后重新编码 `2x64^3` deterministic mu，并从随机初始化重新训练 exact low16 + Q-residual 两阶段扩散。没有加入昂贵且目标重复的 Stage2 teacher loss。

本地真实运行验证已完成：权重转换的 `mu/logvar/reconstruction` 最大绝对误差均为 `0.0`；CUDA 成功导出物理上只含 56 train + 10 validation 的 `[66,2,64,64,64]` latent；multiscale payload 构建成功；独立 dataset audit 返回 `NUMERIC_PASS_REQUIRES_VISUAL_REVIEW`；train-only support 和三方向 low16/low32 montage 已复核；Stage1 两轮两批次 CUDA forward/backward/checkpoint smoke 通过。完整服务器顺序见 `code/ultra/19b_external_anatomy_generation/README_ZH.md`。

当前 Step19 总进度评估：Phase A 100%；Phase B 工程实现与本地验证约 35%，正式服务器训练/生成质量证据尚未开始。相对整个“外部解剖预训练改善最终生成”分支约完成 60%。当前只授权从 `run_prepare_integration.sh` 开始逐阶段运行；Stage2 validation 双种子 promotion 前继续禁止读取 16 例 test。
