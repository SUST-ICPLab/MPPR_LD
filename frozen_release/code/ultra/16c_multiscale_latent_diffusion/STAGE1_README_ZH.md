# Step16C Stage 1：low16 条件扩散运行手册

## 1. 当前科学状态

Step16C Phase A 已完成正式闭环：dataset numeric audit、anatomical-support 人工门禁、FP32/no-AMP 尺度审计和 `selected_low_size=16` 人工门禁均已通过。现在只允许训练 Stage 1：

```text
target       = low_targets，2×16×16×16
condition    = conditions_16，3×16×16×16
channels     = lesion_fraction
               lesion_presence
               anatomical_support_fraction
train / val  = 56 / 10
test         = 物理隔离，不可访问
```

本阶段使用全新随机初始化的 3D conditional U-Net、cosine diffusion、v-prediction、EMA 和固定多噪声 validation。代码没有 Step16B checkpoint 输入参数；训练、恢复、采样和审计都会重新验证整条 Phase A SHA256 证据链。

训练完成只代表噪声预测训练完成，不代表生成成功。正式结论必须来自全部 10 例 validation × 4 个固定采样种子的独立生成审计和人工三视图门禁。

## 2. 上传代码后先核对文件

```bash
cd ~/Projects/Generation\ Learning
conda activate infants

ls code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/SUPPORT_VISUAL_GATE.json
ls code/ultra/16c_multiscale_latent_diffusion/audit/decomposition_scale/SCALE_VISUAL_GATE.json
```

第二个文件必须包含：

```text
status            = PASS
selected_low_size = 16
```

如果任一正式 gate 不存在，不要训练。

## 3. 第一步：只运行 smoke

```bash
RUN_NAME=step16c_stage1_smoke_20260723 \
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_smoke.sh
```

预期最后出现：

```text
TRAINING_COMPLETE_REQUIRES_GENERATION_GATE
```

并生成：

```text
code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_smoke_20260723/
  latest.pt
  checkpoints/best.pt
  run_contract.json
  training_history.json
  training_summary.json
```

smoke 只验证数据合同、显存、前后向、EMA、固定 validation 和 checkpoint 写入，不用于科学结论。

## 4. 第二步：训练第一个正式种子

推荐起始配置适用于 RTX 2080 Ti；`16³` 目标远小于 Step16B 的 `64³`，默认 batch size 8 是合理起点。

```bash
SEED=20260724 \
RUN_NAME=step16c_stage1_low16_seed20260724 \
EPOCHS=1500 \
BATCH_SIZE=8 \
GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=48 \
PATIENCE_EVALUATIONS=30 \
DEVICE=cuda \
RESUME=0 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_train.sh
```

如中断，必须使用完全相同的配置恢复：

```bash
SEED=20260724 \
RUN_NAME=step16c_stage1_low16_seed20260724 \
EPOCHS=1500 \
BATCH_SIZE=8 \
GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=48 \
PATIENCE_EVALUATIONS=30 \
DEVICE=cuda \
RESUME=1 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_train.sh
```

恢复时若数据、gate、代码、模型或超参数发生变化，程序会拒绝继续。正式评价只使用：

```text
outputs/step16c_stage1_low16_seed20260724/checkpoints/best.pt
```

它由 EMA 的固定 validation weighted v-MSE 选择，不使用 test。

## 5. 第三步：生成完整 validation 门禁面板

```bash
SEED=20260724 \
RUN_NAME=step16c_stage1_low16_seed20260724 \
SAMPLE_NAME=step16c_stage1_low16_seed20260724_val_ddim100_g1p5 \
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_sample_val.sh
```

正式采样参数被冻结为：

```text
validation subjects = 全部10例
seeds               = 20260731,20260732,20260733,20260734
sampler             = deterministic DDIM v-prediction
steps               = 100
guidance            = 1.5
precision           = FP32 / no AMP
```

同时使用相同初始噪声生成 lesion-null 反事实样本，用于判断 lesion 条件是否产生局部响应。这里禁止把随机样本与相应真实病例计算逐病例 MAE。

## 6. 第四步：运行独立审计

```bash
SEED=20260724 \
RUN_NAME=step16c_stage1_low16_seed20260724 \
SAMPLE_NAME=step16c_stage1_low16_seed20260724_val_ddim100_g1p5 \
AUDIT_NAME=step16c_stage1_low16_seed20260724_val_gate \
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_audit_val.sh
```

审计检查：

- 生成 low latent 与真实 train/validation 流形的最近邻距离；
- 是否出现训练样本近复制；
- 四个采样种子的组内多样性与整体方差，排除 mode collapse/爆炸；
- lesion-null 反事实的病灶区域响应是否强于非病灶 support 区域；
- 冻结 decoder 下的 low-only 全局脑形和 anatomical-support 对齐；
- 全部文件、checkpoint、采样和 Phase A gate 哈希；
- test 始终未使用；
- 明确确认未计算随机生成图对真实图的逐病例配对误差。

必须返回并检查：

```text
evaluation/step16c_stage1_low16_seed20260724_val_gate/
  STAGE1_AUDIT_STATUS.txt
  stage1_audit_summary.json
  condition_response_metrics.csv
  decoded_support_metrics.csv
  stage1_low16_sagittal.png
  stage1_low16_coronal.png
  stage1_low16_axial.png
```

只有状态为：

```text
NUMERIC_PASS_REQUIRES_STAGE1_VISUAL_REVIEW
```

才允许进入人工门禁。`NUMERIC_FAIL` 时必须停止，不能手工写 PASS。

## 7. 第五步：人工三视图门禁

先把 `stage1_audit_summary.json` 和三张 montage 下载给 Codex 复核。确认 10/10 病例的全局脑轮廓、左右布局和主要低频结构合理，无大块伪影、空脑、结构坍缩或跨 seed 完全复制后，才能执行：

```bash
DECISION=PASS \
REVIEWER="jackey+Codex" \
NOTE="填写本次十例四种子三视图的真实审计结论，说明脑形、伪影、多样性和条件响应" \
SEED=20260724 \
RUN_NAME=step16c_stage1_low16_seed20260724 \
SAMPLE_NAME=step16c_stage1_low16_seed20260724_val_ddim100_g1p5 \
AUDIT_NAME=step16c_stage1_low16_seed20260724_val_gate \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_record_gate.sh
```

该 PASS 只对训练种子 `20260724` 有效，不授权 Stage 2。

## 8. 第六步：完整重复第二个独立训练种子

```bash
SEED=20260725 \
RUN_NAME=step16c_stage1_low16_seed20260725 \
EPOCHS=1500 \
BATCH_SIZE=8 \
GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=48 \
PATIENCE_EVALUATIONS=30 \
DEVICE=cuda \
RESUME=0 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_train.sh
```

随后按第 5、6、7 节，把环境变量中的 seed/run name 改为 `20260725`，独立完成采样、审计和人工 gate。不能因第一个种子通过而省略第二个种子。

## 9. 第七步：双种子晋级

仅当两个目录都存在正式 `STAGE1_VISUAL_GATE.json` 且均为 PASS：

```bash
SEED_A=20260724 \
SEED_B=20260725 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_promote_two_seeds.sh
```

输出：

```text
code/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE1_TWO_SEED_PROMOTION.json
```

双种子晋级后，下一步只授权“5-fold train-only Stage 1 cross-fitting 并导出 OOF low”。它仍不授权 Stage 2、test 解锁或 Step18 synthetic augmentation。

双种子 promotion 完成后的五折 OOF 训练、导出、独立审计与人工 gate 见 `OOF_README_ZH.md`。该流程明确禁止使用 held-out fold 或正式 validation 做 checkpoint selection。

## 10. 当前明确禁止

- 不得加载或继续训练任何 Step16B checkpoint；
- 不得用 test 训练、选 checkpoint、调整阈值或查看生成结果；
- 不得只看 validation noise loss 就宣布生成成功；
- 不得根据某一个漂亮样本调 guidance、DDIM steps 或 sampling seed；
- 不得将随机样本和相应真实病例做逐病例 MAE/PSNR/SSIM 并当作生成质量；
- 不得在两个独立训练种子均 PASS 前开始 cross-fitting；
- 不得在 Stage 1 晋级前实现或训练 Stage 2；
- 不得把当前任何候选样本送入 Step18。
