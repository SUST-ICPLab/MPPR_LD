# 新生儿高分辨率 MRI 生成课题最终交接（论文级完整稿）

更新时间：2026-08-02  
最终状态：**Step19A--Step19G 已闭环；停止扩展；冻结 Step16C Stage2 为生产基线。**  
用途：实验复现、论文方法/结果/讨论写作、答辩审计、后续新课题立项。  
历史记录：`STEP14C_HANDOFF_ZH.md`。本文件是 Step19 系列及当前全课题决策的权威续页。

---

## 1. 最终结论

本课题已经建立可复现的高分辨率新生儿 MRI 条件生成、审计和质量门控流程。外部数据辅助的 Step19A 在 **paired autoencoder 重建** 上获得跨两个 seed 的稳定改善，但这种改善没有自动传递到完整随机生成链。Step19B--G 对随机多尺度生成、随机/确定性高频细化、边缘约束、残差缩放及确定性中尺度细化完成了连续消融，均未建立“优于 Step16C”的质量证据。

最终科研决策：

1. 冻结 `Step16C Stage2` 为最终生产模型和质量地板。
2. 保留 Step19A 为“外部解剖预训练改善 paired 重建”的阳性结果。
3. 将 Step19C--G 作为完整负消融链：失败来自随机低频解剖漂移、高频噪声注入及锐度/结构保持冲突，不是单纯训练轮数不足。
4. 不运行 Step19G 正式五折、第二 seed、官方 validation 或 test；不追加 epoch，不放宽阈值。
5. Step20 的 224 张新合成集通过自身 QC，但不改写 Step18 下游分割阴性结论。

课题可宣告阶段性成功，成功点应是“流程建立、质量门控闭合、外部预训练重建收益及失败机制得到验证”，不能写成“Step19 最终随机生成超过 Step16C”。

---

## 2. 研究目标、模型选择与问题拆分

目标是生成以新生儿为样本、具有较高空间分辨率、解剖结构合理且能够响应病灶条件的 MRI，并检验合成图像能否改善下游病灶分割。

- 最终生产模型：`Step16C Stage2`。
- 选择原因：它仍是完整随机生成路径中经人工视觉检查和质量门控后最可靠的结果。
- Step19B--G 定位：机制研究与负消融，不进入生产主线。

| 问题 | 证据 | 答案 |
|---|---|---|
| 外部解剖数据能否改善 AE 重建？ | Step19A 双 seed | 能，global/lesion L1 均明显下降 |
| 更好的 AE 是否必然改善随机生成？ | Step19B--C | 不能，低频漂移和高频噪声仍主导 |
| 随机 High64 能否恢复可靠细节？ | Step19C oracle | 不能，true-low32 下仍被噪声主导 |
| 确定性高频细化是否更稳？ | Step19D--F | 锐度可改善，但存在支持区域退化 |
| 确定性 Mid32 是否值得扩展？ | Step19G smoke | 工程可行，收益约 0.3%，不足以扩展 |
| 合成增强是否改善分割？ | Step18 | 没有；Dice 无显著改善，Recall 明显下降 |

---

## 3. 数据集、模态和数据边界

| 数据集 | 模态 | 用途 | 数量 |
|---|---|---|---:|
| BONBID HIE | ADC | 目标域、新生儿病灶条件生成 | 82：56 train / 10 validation / 16 test |
| dHCP | T2w | 外部正常解剖预训练 | 340 train / 38 validation |
| FeTA | T2w | 外部胎儿/新生儿解剖预训练 | 72 train / 8 validation |
| 完整外部审计 | 混合域 | 数据契约与来源审计 | 540 例 |

必须披露：

- BONBID 为 ADC，且当前样本全部带病灶；dHCP/FeTA 为 T2w。
- 外部集不能视作 BONBID 的“无病灶对照”。`dataset/domain` 与 `lesion state` 不得混用。
- 外部数据的直接证据覆盖表征学习和重建，不自动构成目标域随机生成提升证据。
- Step19B 对 16 例 test 做过一次性数值审计；其后 Step19C--G 禁止再次访问 test。
- Step19G 未加载官方 validation/test。
- 旧 validation 已影响 warm-start，不能作为 Step19G 新的确认性质量证据。
- 新的质量/泛化主张需要新的 external 或前瞻锁定 holdout。
- 随机生成 OOF 没有一一配对真值，不得报告 paired MAE/PSNR/SSIM。

---

## 4. 评价与质量门控

采用“数值门 + 视觉门 + 数据边界”三层审计。数值 PASS 只授权下一诊断阶段；当数值和视觉冲突时，以解剖合理性和冻结视觉门为准。

- 重建：global L1、lesion L1、decoded MRI MAE。
- 结构：support Dice、support MAE、病灶/条件响应。
- 纹理：gradient energy、gradient distance、high-frequency L1。
- 生成：diversity、condition response、`condition response > 1` 比例。
- 下游：Dice、Recall、小病灶 Recall、95% CI、Holm 校正 p 值。
- 视觉：固定病例/切片三视图，检查脑轮廓、组织边界、噪声、伪影、病灶和条件一致性。

冻结规则：不因结果不理想追加 epoch/seed 或放宽阈值；oracle 只用于定位瓶颈；test 一旦访问不再用于调参或选择。

---

## 5. Step16C、Step18、Step20 主线证据

### 5.1 Step16C

Step16C Stage2 是冻结质量地板。后续方法只有在解剖、纹理、条件响应和稳定性上形成一致改善，才允许替换它；Step19 未满足这一条件。

### 5.2 Step18 下游分割闭环

```text
status=PASS_MAINLINE_CLOSED
STEP18_FINAL_CLOSURE_SHA256=
7F3C083A688CC451DF182363AAF136B62475F65D5CB8A1BFCF06A8236E934741
```

Step16C 合成增强相对 real-only：

| 指标 | 差值/对照 | 95% CI | Holm p | 解释 |
|---|---:|---:|---:|---|
| Dice | 0.3083 vs 0.3108；差值 -0.00249 | [-0.04135, 0.03563] | 1.0 | 无改善证据 |
| Recall | -0.14027 | 未重复推断 | 0.00140 | 显著下降 |
| 小病灶 Recall | -0.15001 | 未重复推断 | 0.03909 | 显著下降 |

Step16C 对其他增强方法的 Dice 差：

| 对照 | Dice 差 | Holm p |
|---|---:|---:|
| traditional | -0.0017 | 1.0 |
| copy-paste | +0.0213 | 1.0 |
| Step13 | +0.0429 | 0.7097 |

论文结论：合成数据没有显著提升 Dice，并伴随 Recall，尤其小病灶 Recall 的明显代价。不能写“合成增强改善分割”。

### 5.3 Step20 新生成集

```text
总数=224；lesion-conditioned=112；lesion-null=112
来源=56个 train-only病例，每来源4张
224/224 qc_pass=1
NEW_SYNTHETIC_SET_GATE=PASS
gate SHA256=967FF4CE606D82B031848F6965EBEBE162C37600C5E95ED66C96E15B23DC489D
```

该 PASS 只证明数据集生产和自身 QC 闭合，不证明下游有效，也不推翻 Step18 阴性结论。

---

## 6. Step19A：外部解剖预训练（阳性结果）

先用外部脑 MRI 学习解剖表征，再用同一 BONBID 划分进行 scratch/transfer 微调，并用两个 seed 配对比较。此阶段评价 paired AE 重建，不是完整随机生成。

| Seed | global L1 相对下降 | lesion L1 相对下降 | support Dice 变化 |
|---:|---:|---:|---:|
| 20260728 | 45.81% | 约 49.5% | +0.001208 |
| 20260729 | 48.83% | 约 58.4% | +0.001406 |

```text
status=PROMOTED
decision=external_anatomy_pretraining_supported
test_used=false
evidence=code/ultra/19_external_anatomy_pretraining/evaluation/
         STEP19_PHASE_A_TWO_SEED_PROMOTION.json

external pretrain checkpoint SHA256=
5FB6DD849F59FE483EBB14ECB1F176E26D13C5591E3FED1DDE990820CB707553
manifest SHA256=
617DD8BEF07D7D62B3A080A4684CEA21F346F98B5E2A23F1BB4B9CC57F3293C1
```

Phase B 按最低 transfer lesion-L1 选择 seed20260729：

```text
lesion-L1=0.017817063909024
checkpoint SHA256=
9A61862DB0BD1ACAEDFC3DBC2E7F4CC3C31D64E088A9683DDB1E3E562B8005B7
```

合法结论：外部解剖预训练在两个 seed 上稳定改善目标域 paired AE 重建。不得外推成“完整随机生成优于 Step16C”。

---

## 7. Step19B：外部表征接入生成链

流程：将 promoted BONBID 权重映射为冻结 `HighResAutoencoder`；确认转换前后 mu/logvar/reconstruction 最大误差均为 0；重编码为 `2 x 64^3` latent；从随机初始化训练 Stage1 low16 和 Stage2 Q-residual64。

Stage1：

```text
seeds=20260730,20260731；status=PASS
checkpoint SHA256=
165740BC79BBBDD824AA9BDB3949F58685EF602FE7286B921BE2ECD9F44210D3
B347C69E6BA2D99EA9D687369E84B42E1DD53005E8004AAE7259DE8D8C1FD6FB
```

Stage2：

```text
seeds=20260732,20260733；status=PASS
selection scores=0.2848282261 / 0.2851165112
selected seed=20260732
selected checkpoint SHA256=
1AA833B4984B8DC40C7BFEF277E5D6779F6038532E43C9D321931F507C03A078
```

一次性 test 数值审计：

```text
status=NUMERIC_PASS_REQUIRES_FINAL_VISUAL_REVIEW
subjects=16；flags=[]；test_used=true
rerun_or_test_driven_retuning_authorized=false
Q max=4.6939e-7
oracle/end-to-end low preservation=1.4305e-6 / 1.1921e-6
manifold fraction=1.0 / 1.0
diversity median=0.718408
condition response median=8.50533
fraction >1=0.9375
gradient oracle/end-to-end=0.0301381 / 0.0289825
support Dice end-to-end=0.651907
```

目录没有独立机器可读 final visual gate JSON。人工视觉解释在 `code/ultra/19b_external_anatomy_generation/STEP19B_QUALITY_BOUNDARY_ZH.md`。三视图显示基本脑形和条件响应可行，但纹理粗糙，不能写成高精度目标已完成。

---

## 8. Step19C：三级随机解剖生成

分解：

```text
low16  = D4(z64)
mid32  = D2(z64) - U2(low16)
low32  = U2(low16) + mid32
high64 = z64 - U2(low32)
dataset SHA256=
2D22C9F35018FA27C10AB2EA46DBD7E75DEB9C59ECFCF2A524AAA95AD78DAF62
```

Mid32 双 seed：

```text
20260734: best epoch=340；score=0.3134085264
checkpoint=351D45EC802FD77B33681E024D15A34430C6EE01E4AA1F64DBCEB5C1128D26B8
20260735: best epoch=310；score=0.3176860373
checkpoint=2E1EF06885D5B7C78BBD6E61A8D095BD70947FA7AEC1C4589D0C37D35797221C

validation numeric=PASS；visual gate=FAIL
audit SHA256=
BB8CAC9DC184D2A2C8326369E0D5BD63ABCB89F76CF801EC77722B757EDAB051
```

Mid32 五折 OOF：

```text
fold counts=11,11,11,11,12；all folds=PASS
updates=4620/fold；56/56唯一heldout；零泄漏
OOF payload SHA256=
438E416F02290AFC52BE306AA721938BF14855CEE72CABACB816809CB18B4CD6
support Dice median=0.69493
condition response median=13.3913；96.43% >1
gradient median=0.02277
```

OOF visual PASS 只授权 High64 诊断，不是最终质量通过。

High64 双 seed：

```text
seeds=20260736,20260737
seed20260737 best epoch=194；best score=0.2845464989542961；final epoch=214
best SHA256=4444AB5F5F68920E6A0644FC33F171AF4BA458F1E88DBD4F2787F713886546B7
final SHA256=BF4BD8C819ECD366ACE68ADF1EF1287A7ED789C56ED8531EDB66F272575B33CB
two-seed stability=PASS
best-score relative difference=0.0104186；curve correlation=0.999927
```

完整链：

```text
real-AE gradient=0.0302733
generated-mid32=0.0222214
High64 seed20260736=0.0330731；seed20260737=0.0338496
support Dice=0.664174
HIGH64_FULL_VISUAL_GATE=FAIL
full sample SHA256=
6C65A4CFAEB2BB98C367784EF00B2A81E9361D5BE4B7829D11B10B3C55446C86
```

Oracle 诊断用 `true-low32 -> High64 -> MRI` 判断正确低频下的细化能力，并对比 `generated-low32 -> only decode` 与 `generated-low32 + High64`：

```text
status=FAIL_HIGH64_STOCHASTIC_STAGE；panel_count=60
true-low32-only gradient=0.0216073
oracle + High64=0.0331802；real-AE=0.0302733
oracle support Dice change=-0.003710
full-chain support Dice change=-0.006488
additional_epochs_authorized=false
```

即使输入 true-low32，High64 仍被噪声主导。gradient energy 升高不是可靠解剖细节，继续增加 epoch 没有依据。

---

## 9. Step19D--F：确定性高频路线

### Step19D paired deterministic High64

```text
seed=20260738
gradient median=0.0268071；Step16C floor=0.0271087
support MAE/Dice=0.219659/0.656804
gate=FAIL
```

随机噪声减少，但纹理仍未达到冻结质量地板。

### Step19E decoded edge-guided refiner

```text
seed=20260740；epochs=100；best epoch=100
checkpoint SHA256=
18401BDF3BF3619E45FE35F0623E9C5638D21CD596FAB8DA049DEAB82B22A1B0

oracle validation:
latent MAE=0.0889673；decoded MRI MAE=0.0210938
gradient=0.0281411；real-AE=0.0302733
support MAE/Dice=0.219042/0.656212
EDGE_VISUAL_GATE=PASS
SHA256=95EBCFB00759425327F301F9929081E541A05EA24C41E76B72EAC1A52F69982B
```

generated-low32 完整链：

```text
gradient 0.0222214 -> 0.0290008；20/20 gradient distance改善
support Dice 0.670662 -> 0.659540
delta=-0.011122；frozen tolerance=0.01；gate=FAIL
gate SHA256=775A943FE14FAE7487FD401A33D040F758D7BFE5195201ECC1AA524D1957A2B2
```

边缘约束可提升锐度，但超过冻结容差地损害支持区域。

### Step19F residual gain

候选 gain=`0.70/0.80/0.90/1.00`，最终 selected gain=1.0。

```text
56/56 gradient distance改善
gradient=0.028984；real-AE=0.029666
support median delta: MAE=-0.015251 / Dice=+0.008742
19/56 Dice下降；8例下降>0.005
subject350最差：Dice=-0.026201；MAE=+0.041785
status=FROZEN_VALIDATION_FAIL_SELECTED_GAIN_EQUIVALENT_TO_STEP19E
closure SHA256=
DDFCF01C9827DCE226CE1A2EFD41C897752A6B3F0047022E44F93F48A3063DA7
```

gain=1.0 与 Step19E 等价，病例级退化仍存在，路线闭合为 FAIL。

---

## 10. Step19G：确定性 Mid32 最终尝试

设计：将随机 Mid32 改为确定性 `16 -> 32` refiner；true-low16 使用 paired latent 和冻结 AE decoded losses；OOF-low16 只做同条件预测一致性，不伪造 paired target；Q2 投影保持 low16；官方 validation/test 未加载。

工程 smoke：

```text
epochs=2；fit=4；heldout=2
checkpoint SHA256=
1CD7FB580045286037C8D12B282865097AD34D531DF038E01C1690D2D59664EF
EMA tensors=142/142 updated；all finite=true
```

| 指标 | warm-start | Step19G |
|---|---:|---:|
| total | 0.724627 | 0.722176 |
| decoded MAE | 0.033985 | 0.033870 |
| decoded gradient L1 | 0.015143 | 0.015107 |
| decoded high-frequency L1 | 0.010759 | 0.010732 |
| OOF consistency | 0.052724 | 0.052424 |

病例级 paired：

```text
subject015 MAE 0.0342206 -> 0.0341076，约0.33%
subject064 MAE 0.0337490 -> 0.0336321，约0.35%
```

OOF 梯度距离：

```text
subject015 low-only 0.0123972 -> Step19G 0.00162388
subject064 low-only 0.0114722 -> Step19G 0.00142170
```

smoke 证明训练、EMA、投影和审计工程可运行，但未导出 warm-start OOF 正式 paired comparator，paired 收益只有约 0.3%。不足以授权正式五折、第二 seed 或再次访问 validation/test。

```text
engineering smoke=PASS
quality promotion=FAIL / not established
formal five-fold=false；second seed=false
validation access=false；test access=false
final decision=STOP Step19G, RETAIN Step16C
```

机器可读闭环：`code/ultra/19g_deterministic_mid32_refiner/evaluation/STEP19G_FINAL_CLOSURE.json`。

---

## 11. 失败机制与因果解释

更多数据只有在分布和任务对齐时才会改善最终目标。当前外部数据主要是 T2w 解剖，目标为 BONBID ADC 病灶条件生成。Step19A 证明其可帮助 AE 表征，但完整链还面对：

1. low16/Mid32 随机采样造成个体解剖漂移。
2. 外部 T2w 与目标 ADC 纹理的域差异。
3. 缺乏唯一真实高频目标时，High64 倾向生成统计上锐利但解剖不可靠的噪声。
4. 边缘损失提高 gradient 的同时可能改变支持区域和局部形态。
5. 目标域 train 只有 56 例，模型自由度增加会提高方差和过拟合风险。

因果链：

```text
外部预训练 -> paired AE重建显著改善（Step19A阳性）
             -> 随机低频生成产生Mid32解剖漂移
             -> 随机High64在true-low32上仍注入噪声（Step19C oracle）
             -> 确定性High64改善锐度但部分病例结构退化（Step19D--F）
             -> 确定性Mid32 smoke仅约0.3%收益（Step19G）
             -> 未形成超过Step16C的完整链证据
```

不继续堆 epoch 的理由：High64 双 seed 曲线相关性 0.999927，失败可重复；oracle true-low32 仍失败；主要确定性替代已测试；Step19G 收益量级过小；继续使用旧 validation 会增加选择偏差。

---

## 12. 文献复核与路线判断

| 方法 | DOI | 与本项目关系 |
|---|---|---|
| PDM | https://doi.org/10.1109/TMI.2024.3483109 | paired LR->HR，不解决随机低频漂移 |
| ASSRDM | https://doi.org/10.1016/j.compbiomed.2024.108003 | paired 超分辨率，前提不同 |
| 3D-SRDM | https://doi.org/10.1002/ima.23093 | 三维 paired SR，未来可参考 |
| Res-SRDiff | https://doi.org/10.1088/1361-6560/ade049 | residual SR，不能修复上游错误解剖 |
| morphology-preserving generation | https://doi.org/10.1038/s42256-024-00864-0 | 标签优先形态保持，最贴合未来方向 |
| image+label generation | https://doi.org/10.1016/j.media.2024.103278 | 联合图像/标签生成，提高结构可控性 |
| LRD-ESR-Net | https://doi.org/10.1109/TMI.2026.3662706 | 与 Step19E 机制接近 |
| HD-MCVN | https://doi.org/10.1088/1361-6560/ae4a7e | 需要 k-space、多对比度和 HR 参考，当前不具备 |

PDM/ASSRDM/3D-SRDM/Res-SRDiff 解决 paired 真实 LR->HR，不能直接修复随机采样得到的错误低频解剖。HD-MCVN 所需输入不存在。理论上更合适的是 label-first morphology-preserving 联合图像/标签生成，但需要可靠新生儿组织标签、新数据契约和新 holdout，属于新课题。

当前范围内继续 Step19G 获得有意义提升的主观先验概率低于约 15%；这是基于消融证据的工程判断，不是统计估计，不应写入论文结果表。

---

## 13. 论文可直接采用的文字

### 方法

> 我们首先在跨数据集胎儿/新生儿脑 MRI 上进行外部解剖表征预训练，再在 BONBID HIE ADC 上完成目标域微调。为检验重建表征提升能否传递至随机生成，我们依次评估两级与三级潜空间生成、随机高频残差、确定性 paired 高频细化、decoded edge-guided 细化、残差增益缩放以及确定性中尺度细化。所有阶段采用预先冻结的数值门、视觉门和数据访问边界；test 仅在 Step19B 做一次性审计，后续不再用于选择。

### 结果

> 外部解剖预训练在两个随机种子上均改善目标域 paired 重建：global L1 相对下降 45.81%--48.83%，lesion L1 相对下降约 49.5%--58.4%。然而，该提升未稳定传递至完整随机生成链。三级随机 High64 虽提高梯度能量，但 oracle true-low32 对照显示新增高频主要表现为噪声，并伴随支持区域 Dice 下降。确定性 edge-guided 细化在 oracle 条件下通过视觉门，但在 generated-low32 完整链中使 support Dice 从 0.670662 降至 0.659540，超过预设容差。最终确定性 Mid32 smoke 的 paired MAE 改善仅约 0.3%，不足以授权正式扩展。因此保留 Step16C Stage2 作为最终生成基线。

### 下游结果

> 在锁定的下游分割评估中，Step16C 合成增强相对 real-only 的 Dice 差为 -0.00249（95% CI -0.04135 至 0.03563；Holm p=1.0），未显示改善；Recall 差为 -0.14027（Holm p=0.00140），小病灶 Recall 差为 -0.15001（Holm p=0.03909）。本研究不支持合成增强改善分割性能的结论。

### 可声明

- 建立新生儿 MRI 高分辨率条件生成、审计和质量门控流程。
- 外部解剖预训练稳定改善 paired AE 重建。
- 系统定位多尺度随机生成中低频解剖漂移和高频噪声机制。
- Step16C 是当前实验范围内最可靠的生成基线。
- 提高重建或 gradient 锐度不足以保证完整随机生成的解剖真实性。

### 禁止声明

- Step19 优于 Step16C。
- 增加外部数据必然提高最终随机生成精度。
- 合成增强改善分割。
- 达到临床级真实性或可直接临床使用。
- 随机 OOF 具有 paired MAE/PSNR/SSIM 优势。
- Step19G 已通过正式五折或独立 validation/test 验证。

---

## 14. 论文图表、复现入口和最终状态

建议主文保留：数据构成表；Step19A 双 seed 表；Step19B--G 门控表；Step18 下游统计表；同病例同切片同窗宽的 Step16C/Step19C/oracle/Step19E 三视图；一张收益传递受阻机制图。不得只挑最佳病例。

只读复核顺序：

```text
1. code/ultra/14c_high_resolution_autoencoder/STEP14C_HANDOFF_ZH.md
2. code/research_workflow_current.md
3. code/ultra/19_external_anatomy_pretraining/evaluation/
   STEP19_PHASE_A_TWO_SEED_PROMOTION.json
4. code/ultra/19b_external_anatomy_generation/STEP19B_QUALITY_BOUNDARY_ZH.md
5. Step19C Mid32 OOF / High64 / oracle gates
6. Step19E edge gate + full-chain gate
7. Step19F closure
8. code/ultra/19g_deterministic_mid32_refiner/evaluation/
   STEP19G_FINAL_CLOSURE.json
9. 本文件
```

| 阶段 | 数值/工程 | 视觉/质量 | 最终用途 |
|---|---|---|---|
| Step16C | 完成 | 当前最佳 | 生产基线 |
| Step18 | 下游闭环 | 阴性结果 | 论文主结果 |
| Step19A | 双 seed PROMOTED | paired 重建立 | 阳性消融 |
| Step19B | numeric PASS | 纹理粗糙 | 过渡实验 |
| Step19C Mid32 | numeric PASS | validation visual FAIL；OOF仅授权诊断 | 失败定位 |
| Step19C High64 | stability PASS | full visual/oracle FAIL | 关键负结果 |
| Step19D | 完成 | FAIL | 确定性消融 |
| Step19E | oracle 改善 | full chain FAIL | 边缘消融 |
| Step19F | gain=1.0 | frozen validation FAIL | 正式闭环 |
| Step19G | smoke PASS | promotion 未建立 | 停止，不扩展 |
| Step20 | 224/224 QC PASS | 不代表下游有效 | 数据资产 |

最终决策字符串：

```text
STOPPED_NO_MEANINGFUL_PROMOTION_RETAIN_STEP16C
```

---

## 15. 后续边界与完整性说明

当前项目不再调参。未来若立新项目：优先获取新生儿组织/病灶形态标签，采用 label-first morphology-preserving 联合生成；设置从未参与选择的新 external/前瞻 holdout；将解剖布局与模态纹理解耦；以结构一致性而非单纯 gradient energy 为主门；只有存在真实 paired LR/HR 时才采用 paired SR 路线。

完整性说明：

- 数值来自已完成并同步的 Step18--20 审计与冻结 gate，本次不重算指标、不访问新 validation/test。
- 2026-08-02 Windows ACL 沙箱允许新增文件但拒绝读取后更新旧 `STEP14C_HANDOFF_ZH.md`，因此采用独立权威续页，避免覆盖历史记录。
- Step19G checkpoint 已绑定 SHA256；training summary 与 heldout audit 的单文件 SHA256 因 ACL 未在本次重新计算，closure 中明确为 `null`，没有伪造。
- 解除 ACL 后只需在旧主交接顶部链接本文件，不应改写冻结结论。

