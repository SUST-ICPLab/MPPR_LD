# Step21 形态审计 v2 更正

首次 `step21_morphology_topology` 使用旧 AE 前景规则，真实病例前景体积分数中位数达到 0.99948，
证明背景被错误纳入。该目录已经标记为 INVALID，不得用于论文。

修正版入口：

```bash
BOOTSTRAP=10000 \
bash code/ultra/21_top_journal_validation/run_morphology_topology_v2.sh
```

v2 严格复算 Step19B 冻结的 `processed_image_anatomical_support_hist4096_v1`，并在运行时要求 56 个
真实 train 病例的 support fraction 与既有 `case_contract_audit.csv` 最大误差不超过 `1e-7`。
输出写入新目录 `evaluation/step21_morphology_topology_v2/`，不会覆盖首次运行的审计痕迹。
