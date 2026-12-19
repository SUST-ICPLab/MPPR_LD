# STEP14C 交接续页：Step21 内部论文指标

日期：2026-08-04

本续页是 `STEP14C_HANDOFF_ZH.md` 的追加记录。原文件受 Windows ACL 限制无法原位更新，历史内容未覆盖。

模型开发最终停止并保留 `Step16C Stage2`，决策字符串为：

```text
STOPPED_NO_MEANINGFUL_PROMOTION_RETAIN_STEP16C
```

Step20 已完成 224/224 数值 QC、train-only 分布 proxy 和 112 对 counterfactual 条件局部性审计。
后续不再训练生成模型、不追加 epoch/seed、不访问 BONBID test。

论文补充实验范围固定为：冻结医学 3D AE learned-feature 分布指标、无分割网络的全局前景形态/拓扑、
内部 train-vs-validation memorization screening、56 个 source 的 two-variant repeatability 和病例级统计区间。

按用户决定，本阶段不做：独立外部泛化、专家盲审、下游分割。

新增实现和逐条服务器命令：

```text
code/ultra/21_top_journal_validation/STEP21_INTERNAL_METRICS_HANDOFF_ZH.md
code/ultra/21_top_journal_validation/SERVER_COMMANDS_INTERNAL_ONLY_ZH.md
```

执行顺序必须是 internal manifest -> medical encoder -> morphology/topology -> internal privacy ->
two-variant stability -> final compile。每一步同步结果并审计后才能继续。

声明边界：医学 AE 属于生成链内部表征，只能作为 learned-feature 敏感性分析；形态结果不是
segmentation；隐私结果不是 differential privacy 保证；两个 variant 不能称为广泛多 seed 稳健性。
