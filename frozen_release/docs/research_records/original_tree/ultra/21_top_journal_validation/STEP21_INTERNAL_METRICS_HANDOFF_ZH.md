# Step21 内部补充指标交接

日期：2026-08-04

当前模型开发已经停止，生产基线为 `Step16C Stage2`，冻结结论为：

```text
STOPPED_NO_MEANINGFUL_PROMOTION_RETAIN_STEP16C
```

已有 Step20 结果包括 224/224 数值 QC、pooled-feature 分布收缩证据和 112 对 counterfactual
条件局部性阳性结果。新增数据没有稳定转化为优于 Step16C 的完整随机生成质量，因此不再追加训练。

本次新增代码只补论文审计指标：冻结医学 3D AE learned-feature 分布、无分割模型的全局形态/拓扑、
内部 train-vs-validation memorization screening、56 个 source 的 two-variant repeatability，以及最终统计汇总。

明确排除：BONBID test、独立外部泛化、专家盲审、下游分割、新模型训练、追加 epoch/seed。

服务器逐条指令见：

```text
code/ultra/21_top_journal_validation/SERVER_COMMANDS_INTERNAL_ONLY_ZH.md
```

执行顺序严格为：manifest -> medical encoder -> morphology -> privacy -> stability -> compile。
每个输出目录同步后先审计，不能跳过 gate。

当前本地验证：新增 Python 文件已通过 `compileall`；本机没有 scipy/nibabel，无法做数值运行测试；
Windows 本机没有 bash，shell 入口需在 Linux 服务器检查。主 `STEP14C_HANDOFF_ZH.md` 仍被 Windows ACL
拒绝原位更新，因此同目录新增权威续页 `STEP14C_HANDOFF_ZH_STEP21_ADDENDUM.md`，不覆盖冻结历史。
