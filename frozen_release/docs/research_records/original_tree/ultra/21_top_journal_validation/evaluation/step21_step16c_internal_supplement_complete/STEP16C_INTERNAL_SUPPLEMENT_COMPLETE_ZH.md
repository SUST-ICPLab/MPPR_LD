# Step16C 顶刊内部补充实验最终汇总

## 冻结对象

- 最终生成模型：Step16C Stage2。
- Stage1 seeds：20260724、20260725；Stage2 selected seed：20260727。
- 推理参数：Stage1 DDIM100/CFG1.5；Stage2 DDIM100/CFG1.0。
- Step19B AE 只作为 learned medical evaluation encoder，不是生成模型。
- Step21 未访问 BONBID test，未训练下游分割，未继续训练或调参。

## 医学 learned-feature 分布

- FID3D=21.4748，95% CI 16.2536--29.0178。
- KID3D=9.9574；MMD=0.01914。
- precision/recall/density/coverage=1.0000/1.0000/0.9643/1.0000。
- synthetic/real diversity ratio=1.0783，95% CI 1.0311--1.1260。
- 该 encoder 与目标数据/生成研究相关，只能作为敏感性分析；PRDC 饱和不能证明临床真实性。

## Counterfactual 条件局部性

- 112 对；lesion delta median=0.1024。
- outside delta median=0.001671。
- response ratio median=58.81，112/112 大于 2。
- 证明条件影响集中于输入 mask，不证明病灶真实性或分割准确率。

## Step16C 全局 support 形态

- support_volume_fraction: real median=0.2507, synthetic median=0.4479, paired delta=0.2140, Holm p=6.04e-10.
- component_count_ge_min: real median=3.0000, synthetic median=7.2500, paired delta=2.7500, Holm p=5.68e-07.
- largest_component_ratio: real median=0.9984, synthetic median=0.9977, paired delta=-0.0006, Holm p=0.0641.
- euler_characteristic: real median=-1846.5000, synthetic median=-146.7500, paired delta=1715.7500, Holm p=6.04e-10.
- surface_area_proxy: real median=134849.0000, synthetic median=169613.0000, paired delta=42111.5000, Holm p=5.68e-07.
- compactness: real median=0.0117, synthetic median=0.0210, paired delta=0.0084, Holm p=8.29e-07.
- left_right_symmetry_dice: real median=0.8816, synthetic median=0.9090, paired delta=0.0297, Holm p=3.1e-06.
- center_of_mass_shift: real median=0.0718, synthetic median=0.0390, paired delta=-0.0284, Holm p=1.02e-09.

主要解释：生成 support 偏大、更加居中/对称且拓扑更平滑；这是分布偏差，不否定生成流程工程成功。

## 内部隐私筛查

- exact image hash matches=0。
- pooled matched AUC=0.520。
- medical-AE matched AUC=0.501。
- medical-AE source-nearest fraction=0.857；由于 source 是 conditioning 输入，不能直接解释为隐私泄漏。

## 双变体重复性

- intensity mean relative difference median=1.32%。
- gradient relative difference median=1.99%。
- support-volume relative difference median=2.04%。
- symmetry relative difference median=0.95%。
- condition-response relative difference median=9.62%。
- 仅有两个变体，不能表述为广泛多 seed robustness；最差病例必须在补充材料披露。

## 最终边界

Step16C Stage2 是本项目冻结且成功的最终生成模型。内部补充指标支持其条件响应、工程完整性和总体双变体重复性，同时揭示全局形态偏差与病例级尾部风险。独立外部泛化和专家盲审按本阶段范围未实施；不新增下游分割。
