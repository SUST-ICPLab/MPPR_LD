# STEP14C 交接最终续页：Step21 顶刊内部补充结果

日期：2026-08-04

本续页追加于 `STEP14C_HANDOFF_ZH.md`。历史主文件受 Windows ACL 保护，未覆盖。

## 1. 最终冻结对象

```text
最终生成模型 = Step16C Stage2
Stage1 seeds = 20260724, 20260725
Stage2 selected seed = 20260727
Stage2 checkpoint SHA256 = D9CC521F229B42DB390A79DACCEFB26E35EFC24DE0171EF73812D91F9104C7FD
Stage1 sampling = DDIM100, CFG1.5
Stage2 sampling = DDIM100, CFG1.0
```

Step20 的 224 张合成图像由上述 Step16C 冻结生成链产生。Step14D `highres_c2_s64` 是图像解码器。
Step19B/Step14C AE 只作为 learned medical evaluation encoder，不是被评估生成模型。

权威 scope：

```text
code/ultra/21_top_journal_validation/evaluation/step21_step16c_scope/STEP16C_EVALUATION_SCOPE.json
```

## 2. 内部补充实验完成状态

最终状态：

```text
COMPLETE_STEP16C_INTERNAL_SUPPLEMENT_EXTERNAL_EXPERT_EXCLUDED
```

权威结果：

```text
code/ultra/21_top_journal_validation/evaluation/
step21_step16c_internal_supplement_complete/
  STEP16C_INTERNAL_SUPPLEMENT_COMPLETE.json
  STEP16C_INTERNAL_SUPPLEMENT_COMPLETE_ZH.md
```

完成内容：224/224 数值 QC、pooled proxy 分布、冻结医学 AE learned-feature 分布、counterfactual
条件局部性、Step16C 冻结 support 形态/拓扑、内部 train-vs-validation memorization screening、
56 个 source 的 two-variant repeatability、病例级 bootstrap 区间及最差病例定位。

未实施且不得暗示完成：独立 external 泛化、专家盲审、下游分割、追加训练/epoch/seed、BONBID test 重用。

## 3. 核心结果

医学 learned-feature 主分析按 56 个 source centroid：FID3D 21.4748（95% CI 16.2536--29.0178），
MMD 0.01914，多样性比 1.0783（95% CI 1.0311--1.1260）。KID 区间跨 0，PRDC 接近饱和；
该 encoder 与研究链相关，只能作为敏感性分析，不能证明临床真实性。

112 对 counterfactual：lesion delta 中位数 0.1024，outside delta 0.001671，响应比 58.81，
112/112 大于 2。该结果证明条件影响高度集中于输入 mask，不证明病灶真实性或分割准确率。

Step16C 冻结 support 形态审计显示系统性分布偏差：support 体积分数真实/生成中位数为
0.2507/0.4479；生成结果更大、更居中、更对称且拓扑更平滑。8 项预设指标中除最大连通分量比例外，
其余 7 项 Holm 校正后显著。该结果不否定生成流程成功，但必须作为论文限制和分布偏差证据报告。

内部隐私筛查：精确图像哈希重复 0；pooled/medical-AE 匹配 AUC 为 0.520/0.501，均接近随机水平。
medical-AE source-nearest 比例 0.857，说明来源条件保留较强；由于 source 本身是 conditioning 输入，
不能直接解释为隐私泄漏或差分隐私保证。

双变体中位相对差异：强度均值 1.32%，梯度 1.99%，support 体积分数 2.04%，左右对称 0.95%，
条件响应 9.62%。总体重复性良好，但存在病例级尾部风险：439 的强度/梯度、263 的最大连通分量、
309 的 Euler/质心、355 的条件响应最不稳定。只有两个变体，禁止称为广泛多 seed robustness。

## 4. 有效与废弃目录

有效形态结果：

```text
code/ultra/21_top_journal_validation/evaluation/step21_morphology_topology_step16c/
```

废弃形态结果：

```text
code/ultra/21_top_journal_validation/evaluation/step21_morphology_topology/
```

废弃原因：首次规则把真实图像中位 99.948% 体素误判为前景。目录保留审计痕迹，但不得引用。
修正版逐病例复算 Step16C `processed_image_anatomical_support_hist4096_v1`，与冻结 reference 的最大误差
仅 `8.33e-17`。

有效隐私结果为 `step21_privacy_internal_val_v2/`；首次入口因 NPZ object 字符串被安全加载器拒绝而停止，
未产生可报告结果。v2 使用 pickle-free Unicode 归档，数值 embedding 未改变。

## 5. 论文最终表述

可声明：Step16C Stage2 是本项目冻结且成功的最终生成模型；数值/视觉 gate、条件局部性和总体双变体
重复性得到支持；补充审计同时发现 learned-feature 指标敏感性差异、全局形态分布偏差和病例级尾部风险。

禁止声明：临床级真实性、完美分布覆盖、正式隐私保证、广泛多 seed 稳健性、独立外部泛化、专家一致性、
下游分割获益，或 Step19 生成模型优于 Step16C。
