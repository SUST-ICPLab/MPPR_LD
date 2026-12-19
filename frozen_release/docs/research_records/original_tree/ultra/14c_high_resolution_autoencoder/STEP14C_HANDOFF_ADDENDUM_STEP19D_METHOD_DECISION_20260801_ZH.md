# Step14C 总交接补充：Step19D 方法决策（2026-08-01）

Step16C Stage2（base_channels=40，seed=20260727）继续作为不可退化的生产质量基线。它已完成双 seed validation、一次性 16 例 final-test 和三视图人工 PASS。

Step19C High64 的 full-chain 和 true-low32 oracle 均为视觉 FAIL，状态为 `FAIL_HIGH64_STOCHASTIC_STAGE`。这证明当前独立随机高频阶段本身失败；禁止继续增加 High64 epoch，禁止访问或重跑旧 test。

下一阶段仅授权 `step19d_deterministic_paired_high_frequency_refiner`：先做同病例 true-low32 到 true-high64 residual 的确定性 Q2 refiner oracle 上限，使用 paired Charbonnier/L1、高频梯度和 support/lesion 加权损失。只有 oracle 三视图不低于 Step16C 才允许接入 Mid32 cross-fit OOF。

外部 dHCP/FeTA 类数据只用于 AE、表征和 anatomy prior 预训练，不得作为未配对 high-frequency target。更多数据不保证单调提升；跨模态/病理域混合可产生 negative transfer。所有候选必须以 Step16C 为非退化地板，使用同一 validation 病例、双 seed、三视图、结构指标和下游分割门禁；未超过基线就回退 Step16C。

完整决策：

```text
code/ultra/19c_three_scale_anatomy_generation/STEP19D_METHOD_DECISION_20260801_ZH.md
```
