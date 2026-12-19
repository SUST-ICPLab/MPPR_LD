# 顶刊投稿前实验审计（2026-08-04）

## 结论先行

当前项目的技术闭环已经足够支撑一篇严谨的方法学论文，但还不足以支撑“临床级高真实性生成”或“合成增强改善分割”的顶刊主张。Step19A--G 已经回答了内部机制问题；继续增加模型复杂度、epoch 或随机 seed，预期收益低。顶刊差距主要在独立泛化、临床可信度、分布质量和安全性证据。

当前冻结项不得改变：

```text
production baseline = Step16C Stage2
Stage1 DDIM steps = 100
Stage1 guidance scale = 1.5
Stage2 DDIM steps = 100
Stage2 guidance scale = 1.0
Step19G = engineering smoke only, not promoted
official validation/test = do not reopen for tuning
```

## 已经足够强的部分

| 项目 | 已有证据 | 判断 |
|---|---|---|
| 外部预训练 | Step19A 两 seed、paired L1、manifest/hash | 足够支持重建阳性结论 |
| 多尺度机制 | Mid32 OOF、High64 双 seed、oracle、D/F/G 消融 | 足够支持失败归因 |
| 数据审计 | 540 例契约、train-only OOF、零泄漏记录 | 强 |
| 生成参数选择 | Step20 39 候选、39 组 montage、人工 gate | 足够说明 baseline 采样参数不是随意选的 |
| 下游任务 | Step18 多 seed、Dice/Recall/Holm | 足够支持阴性下游结论 |
| 复现性 | checkpoint、manifest、closure、SHA256 | 强，但需要整理公开版本 |

## 必须补充（优先级 P0）

### P0-1 独立外部泛化

这是最关键缺口。dHCP/FeTA 是 T2w 外部预训练集，不是目标 ADC/HIE 的独立测试集；不能用它们证明 BONBID 目标域泛化。

建议：获取至少一个未参与训练或选择的新生儿 ADC/HIE 队列，最好两个中心。若只能获得一个队列，至少锁定 20--30 例，并在实验开始前固定 manifest。

固定参数：

```text
model = frozen Step16C Stage2
sampler = Stage1 DDIM 100 / guidance 1.5
          Stage2 DDIM 100 / guidance 1.0
samples_per_condition = 8 或 10
fixed_generation_seeds = 5 个预注册 seed
no checkpoint selection on external data
metrics = support/condition/texture/distribution + visual gate
```

最低报告：脑支持 Dice/MAE、病灶条件响应、null false-positive rate、gradient distance、每病例均值和 95% bootstrap CI。外部结果只能在 manifest 锁定后产生。

### P0-2 独立专家视觉研究

顶刊不能只用单作者人工 gate 证明“图像可信”。建议 3 名有新生儿神经影像经验的读者，盲法、随机化、真实/合成混排。

建议设计：

```text
60 个病例：30 real + 30 synthetic（或各50）
3 名 reader；每例脑轮廓、内部解剖、纹理、病灶一致性四项 1--5 分
20%病例重复呈现，用于 intra-reader agreement
reader 不知道来源、seed、模型版本
主要终点：real-vs-synthetic 可辨识率及总体质量分
统计：ICC(2,k)、Fleiss kappa、reader-random-effects mixed model
```

如果样本量受限，至少完成 30 real + 30 synthetic、3 readers，并把它定义为可行性 reader study，不写成临床等价性证明。

### P0-3 生成分布质量与模式崩溃

现有 gradient、support Dice、diversity 很有价值，但还缺少特征空间的 distributional precision/recall 和覆盖度。

建议从 train-only 病例产生 560--1120 张合成图（56 来源，每来源 10--20 张），与等量真实 train 图比较：

- 使用仅在 train 上拟合的 3D MRI encoder，或明确来源的医学自监督 encoder。
- 计算 3D feature FID/KID、MMD、precision/recall、coverage、per-case diversity。
- 报告 lesion-conditioned 与 lesion-null 分层结果。
- 不使用 ImageNet 2D 特征替代 3D 医学特征，不把 FID 单独作为真实性结论。

## 建议补充（优先级 P1）

### P1-1 条件控制的正式全量审计

13b 已有 controllability stress 文件，但论文主线应把条件控制独立成正式结果，而不是只引用 smoke。对每个 train-only source 生成 10 个样本，使用独立、只在真实 BONBID train 上训练的 lesion detector/segmenter 评估：

```text
conditioned sensitivity / specificity
lesion centroid error (mm)
volume ratio generated/condition mask
null false-positive volume
number-of-lesions consistency
```

报告 56 病例的中位数、IQR、95% CI，并按小/中/大病灶和 focal/multifocal/diffuse 分层。不要用生成器自身 mask 作为“预测真值”。

### P1-2 合成增强的严格外部效用

Step18 已显示内部下游 Dice 无显著改善且 Recall 下降。若论文保留下游效用主张，必须增加未参与生成/调参的外部分割集；否则应明确写成“在当前目标域上未改善”。

固定训练协议：real-only、real+synthetic、traditional、copy-paste 四臂；相同训练预算、相同增强、5 个 segmentation seeds；病例级 bootstrap 10,000 次；主要终点 Dice，次要终点 lesion Recall、小病灶 Recall、95th HD。

### P1-3 外部预训练来源消融

当前 Step19A 支持“联合外部预训练”而非每个数据集的独立贡献。若论文标题突出 multi-dataset anatomy pretraining，补一个小型、只在 train/validation 上完成的三臂：

```text
BONBID scratch
BONBID + dHCP
BONBID + FeTA
BONBID + dHCP + FeTA
```

每臂至少 2 seeds；只评价 paired AE 重建，不重新启动 Step19C--G。主要终点 lesion L1，次要终点 global L1、support Dice；报告 seed random-effect 和效应量。

### P1-4 隐私和记忆泄漏

生成医学图像的顶刊审稿通常会问是否复制训练病例。对每个 synthetic sample 做：

- 与所有 train/validation/test real 的 NCC/SSIM/feature distance 最近邻。
- train-vs-heldout nearest-neighbor distance 分布。
- membership inference 或 threshold attack 的 AUC。
- 训练病例和合成图的局部病灶相似性人工复核。

阈值必须在独立 calibration 子集上预注册，不能看完结果后挑阈值。

## 参数和统计规范

1. 所有生成实验固定 `DDIM=100`、Stage1 `guidance=1.5`、Stage2 `guidance=1.0`；Step20 已对 39 个候选进行过人工选择，不应再次用 test 调参。
2. 生成质量使用病例级聚合，不把切片当独立样本。
3. 置信区间优先病例级 bootstrap 10,000 次；配对比较用 paired permutation 10,000 次。
4. 多指标/多臂比较预先指定 primary endpoint，并使用 Holm 或 Benjamini-Hochberg；报告效应量而非只报 p 值。
5. seed 作为随机效应或至少报告 5 个 seed 的均值、标准差、最小/最大值。
6. 任何新的外部数据只用于最终泛化，不参与 checkpoint、epoch、guidance、threshold 选择。
7. 随机生成不存在 paired target 时，不报告 PSNR/SSIM/MAE 作为“真值重建”；改用 distributional、condition、structure 和 expert metrics。

## 不建议再做的实验

- Step19G 增加 epoch、第二 seed或正式五折：已有 smoke 收益约 0.3%，且 Step19C--F 已显示机制瓶颈。
- 重新访问旧 validation/test 以挑选更好 checkpoint、guidance 或图像。
- 继续增加 High64 gradient/edge loss：oracle 已证明高频增量主要是噪声或结构损害。
- 只增加更多 T2w 外部数据并宣称 ADC 随机生成必然提升。
- 只报告 FID、gradient 或 montage 作为高精度真实性证明。

## 顶刊可行性判断

| 目标主张 | 当前状态 | 补齐后 |
|---|---|---|
| 外部解剖预训练改善 AE 重建 | 已成立 | 可投稿方法学结果 |
| 完整随机生成优于 Step16C | 未成立 | 需要新路线和新 holdout，不能靠补参数 |
| 新生儿 MRI 视觉真实性 | 单作者 gate，不足 | P0-2 专家研究后才稳健 |
| 目标域外部泛化 | 缺独立 ADC/HIE | P0-1 后才可主张 |
| 合成增强改善分割 | 当前阴性 | 只能改为负结果，或用 P1-2 新外部集重检验 |
| 医学图像生成安全性 | 未完整报告 | P1-4 后才完整 |

如果目标是 Medical Image Analysis、IEEE TMI、Nature Biomedical Engineering 等顶级期刊，至少完成 P0-1、P0-2、P0-3；P1-1 和 P1-4 强烈建议一并完成。没有新的独立 ADC/HIE holdout 时，不建议把论文包装成临床泛化论文，应定位为“新生儿 MRI 生成流程、外部解剖预训练重建收益及多尺度随机生成失败机制”。

## 最小执行顺序

```text
1. 锁定新的 external ADC/HIE manifest（不访问旧 test）
2. 用冻结 Step16C 和固定 DDIM/guidance 生成外部评估样本
3. 完成 structure/condition/distribution metrics + 95% CI
4. 完成3-reader blind visual study
5. 完成 train-vs-heldout privacy/nearest-neighbor audit
6. 最后决定是否需要 P1-2 下游外部效用；不要先重训生成模型
```

最终原则：顶刊质量来自独立证据和可证伪性，不来自继续堆 epoch 或增加一个复杂模块。
