[最终冻结状态（2026-09-20 整理）](../../../docs/FINAL_STATUS_ZH.md)：Step16C Stage2 已完成冻结与最终门禁。以下为 Phase A / Stage1 时期的历史操作记录，不代表最终完成状态。

# Step16C：严格投影的多尺度 64³ Latent Diffusion

## 1. 历史状态（Phase A 时期）

当前只完成并开放 **Phase A：数据、条件、代数和尺度审计**。尚未开放 diffusion 训练。

这是有意设置的科学停止点：Step16B 新发现的旧 `foreground` 条件在82例中几乎全为1，不能表示
脑轮廓；若不先修复并人工检查新条件，直接训练新网络可能重复失败。

固定输入：

```text
Autoencoder checkpoint = code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt
latent payload         = code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt
latent source          = deterministic mu
input / latent         = 1×128³ / 2×64³
split                  = 56 train / 10 validation / 16 locked test
```

冻结源 latent 共82例，仅用于验证固定身份和 canonical split。Phase A 两个 `.pt`、metadata 和病例
审计只物化66例：56 train + 10 validation。16例 test 只在 `test_isolation` 中保存锁定 subject ID；
不包含 test tensor、metadata、NIfTI 路径/哈希、逐病例统计或 montage。

本地归档已知身份：

```text
Autoencoder SHA256 = F3D4968159F75A78EBDB4E5CF20C266089139C56835878CDDD4C45201C51C361
latent SHA256      = 16F07AA7F0543BA5EFC03194CA94AC7FFA21A4E776423F5FA7032BFDD2FAFEA1
```

服务器脚本会重新计算并强制核对 Autoencoder、latent、canonical split 和实际 decoder 实现的
SHA256；provenance 还绑定66例 train/validation 图像与掩膜的逐文件 SHA256，不能仅凭文件名继续。

## 2. 为什么不能继续用 Step16B foreground

旧条件：

```text
foreground = percentile_normalized_image > -0.95
```

实际 `foreground_fraction_64`：

```text
min=0.988705, median=0.995743, mean=0.995477, max=1.0
```

它接近常数1，没有提供解剖边界。旧 QC 中的 `outside_foreground` 也不是脑外区域，因此旧的
“脑外泄漏率”解释已撤回。视觉脑形崩坏、低频 latent 离群和高频不足结论仍有效。

Step16C 使用新的 `anatomical_support`。它对每个 train/validation 病例使用固定4096-bin量化直方图
估计非零模态背景；它不是人工脑分割，必须经过 train-only montage 人工检查。

## 3. 精确多尺度合同

对只用56 train统计量标准化后的 latent `x`：

```text
D = avg_pool3d(kernel=4, stride=4)
U = nearest repeat-interleave(factor=4)
P = U D
Q = I - P

low      = D(x)       # 2×16³
residual = Q(x)       # 2×64³
x        = U(low) + residual
D(residual) = 0
```

构建和独立审计均要求：

```text
max_abs(x - U(low) - residual) < 1e-6
max_abs(D(residual))            < 1e-6
```

未来 residual diffusion 的训练噪声、预测和每个反向采样步都会投影到 `Q` 子空间。这能严格阻止
第二阶段修改第一阶段确定的低频块均值。

## 4. 新条件通道

由128³ lesion 和 anatomical support 直接构造64³/16³条件：

```text
channel 0 = lesion_fraction
channel 1 = lesion_presence
channel 2 = anatomical_support_fraction
```

新 support 规则：

```text
finite = isfinite(image)
nonzero = image[finite AND image != 0]
dynamic_range = max(image[finite]) - min(image[finite])

在完整 finite dynamic range 上建立固定4096-bin直方图
mode_bin = argmax(histogram_count)
background_level = mode_bin 内非零值的 median

nonzero_tolerance = max(1e-8, 1e-8 × dynamic_range)
candidate = finite
            AND abs(image) > nonzero_tolerance
            AND image > background_level + 0.01 × dynamic_range
support = candidate UNION lesion
```

禁止用 `np.unique/argmax` 估计浮点精确众数；插值背景可能没有重复值，该方法会退化为选择最小值。

预注册数据 gate：

- payload 中全部66例 train/validation 的 support fraction 位于 `[0.10, 0.50]`；
- lesion 必须100%包含在 support；
- image/mask shape、spacing、sform/qform（含 qfac）geometry 一致；
- train 条件通道标准差不得接近0；
- test 在 payload 和逐病例报告中物理缺席，montage 进一步只能展示 train；
- numeric PASS 不等于最终 PASS，必须另行记录人工视觉 gate。

## 5. Phase A 正确运行顺序

### 5.1 进入环境

```bash
cd ~/Projects/Generation\ Learning
conda activate infants
```

### 5.2 确认冻结文件身份

```bash
sha256sum \
  code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt \
  code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt
```

预期分别为：

```text
F3D4968159F75A78EBDB4E5CF20C266089139C56835878CDDD4C45201C51C361
16F07AA7F0543BA5EFC03194CA94AC7FFA21A4E776423F5FA7032BFDD2FAFEA1
```

若不同，停止，不要构建。

### 5.3 构建独立 Step16C payload

首次运行：

```bash
bash code/ultra/16c_multiscale_latent_diffusion/run_build_dataset.sh
```

只有明确重建同一目录时才使用：

```bash
OVERWRITE=1 bash code/ultra/16c_multiscale_latent_diffusion/run_build_dataset.sh
```

输出：

```text
code/ultra/16c_multiscale_latent_diffusion/dataset/
  step16c_multiscale_latents.pt
  step16c_conditions_only.pt
  case_contract_audit.csv
  metadata.csv
  build_summary.json
  BUILD_PASS.txt
```

`BUILD_PASS` 只表示构建过程自检通过，不允许训练。

两个 `.pt` 均只含66例 train/validation。`conditions-only` 中的条件、metadata、split、provenance 和
test-isolation 必须与完整 payload 逐项一致；`BUILD_PASS.txt` 的完整状态是
`BUILD_PASS_REQUIRES_INDEPENDENT_AUDIT`。

### 5.4 运行独立审计

```bash
bash code/ultra/16c_multiscale_latent_diffusion/run_audit_dataset.sh
```

必须查看：

```bash
cat code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/AUDIT_STATUS.txt
cat code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/audit_report.md
```

预期状态：

```text
NUMERIC_PASS_REQUIRES_VISUAL_REVIEW
```

独立审计会复核66/82张量形状、active/source index、stored split、full/conditions-only schema、固定
文件身份、66例 NIfTI 哈希、OOF 映射、train-only normalization、严格代数和全部条件重算。还必须满足：

```text
flags = []
split_counts = {train: 56, val: 10}
reconstruction / D(residual) / condition recompute < 1e-6
```

需要下载并交给 Codex 检查：

```text
code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/audit_summary.json
code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/audit_report.md
code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/independent_case_audit.csv
code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/anatomical_support_train_only_montage.png
```

2026-07-23 的服务器正式结果已由 Codex 复核：numeric audit `flags=[]`，train-only support montage
判定 PASS。当前这一版 payload 可以继续执行5.5；若以后重建 payload，必须重新停在这里复核。

### 5.5 人工 support gate（收到明确判定后才执行）

如果 Codex 检查后明确判定 PASS，才按届时给出的 NOTE 执行：

```bash
DECISION=PASS \
REVIEWER="jackey+Codex" \
NOTE="这里必须填写实际视觉审计结论，不能写占位文本" \
bash code/ultra/16c_multiscale_latent_diffusion/run_record_support_gate.sh
```

该记录同时绑定 dataset、train-only montage 和 numeric audit 的 SHA256，任一文件变化都会失效。

### 5.6 deterministic 16³/32³ scale audit

只有 support gate 已正式 PASS，且整条 numeric/manual/provenance 哈希链仍一致，才运行：

```bash
DEVICE=cuda bash code/ultra/16c_multiscale_latent_diffusion/run_scale_audit.sh
```

它只使用6例 train，比较：

```text
完整 mu 经冻结 decoder
16³ block-low 经冻结 decoder
32³ block-low 经冻结 decoder
```

输出三视图、paired metrics 和 `READY_REQUIRES_SCALE16_VISUAL_DECISION`。这里的 paired MAE 合法，
因为这是同一真实 latent 的确定性尺度审计，不是随机生成评价。

三张 montage 返回并确认 low16 后，使用 `run_record_scale_gate.sh` 冻结 `selected_low_size=16`。当前
factor-4 schema 不能直接选择32；若 low16 不合格，应判定 FAIL 并建立新的32³数据合同，不能偷换尺度。

2026-07-23 服务器正式审计已完成：6例 train 的三视图均显示 low16 保留全局脑形；尽管 low32
确定性重建更清晰，当前合同在任何 diffusion 结果出现前正式选择并冻结 low16。现在可记录
`decomposition_scale_visual=PASS, selected_low_size=16`；记录完成前仍不得启动训练。

## 6. 后续预注册顺序

Phase A 完成后仍按以下顺序推进：

1. 低频16³若保留全局脑形，冻结尺度；否则在任何 diffusion 结果出现前改为32³；
2. 只训练 Stage 1 low diffusion；
3. 全10 validation、每例4 seed 做 low-only gate；
4. Stage 1 PASS 后，训练5个 train-only cross-fit low 模型并导出 OOF low；
5. 训练 Stage 2 residual：正式候选使用50%真实 low + 50% OOF low；
6. residual 噪声、预测和采样始终在 `Q` 子空间；
7. 先做 true-low + generated-residual oracle gate；
8. 再做 generated-low + generated-residual 端到端 gate；
9. 两个独立训练 seed 都通过后，才冻结模型和阈值；
10. 最后一次性解锁 test；test 后禁止返回调参；
11. test PASS 后才允许进入 Step18 synthetic augmentation。

## 7. 当前禁止事项

- 禁止复用 Step16B diffusion 权重；
- 禁止复用旧 foreground condition；
- 禁止追加 Step16B epoch 或继续盲调 sampler；
- 禁止现在生成 test；
- 禁止把 Step16B 样本加入 Step18；
- 禁止仅凭训练/固定噪声 validation MSE 宣布生成成功；
- 禁止绕过人工 support/scale gate 直接训练。

## 8. 2026-07-23 Phase A 正式闭环与 Stage 1 开放

服务器正式 `SCALE_VISUAL_GATE.json` 已记录：

```text
gate              = decomposition_scale_visual
status            = PASS
selected_low_size = 16
reviewer          = jackey+Codex
```

因此 Phase A 现已完整闭环，Stage 1 low16 diffusion 正式开放。新增的训练、完整 validation 采样、独立审计、单种子人工门禁和双种子晋级流程见：

```text
code/ultra/16c_multiscale_latent_diffusion/STAGE1_README_ZH.md
```

Stage 1 仍不授权 Stage 2、test 解锁或 Step18 synthetic augmentation。
