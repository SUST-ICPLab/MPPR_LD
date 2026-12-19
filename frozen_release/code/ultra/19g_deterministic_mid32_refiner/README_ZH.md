# Step19G：确定性 Mid32 解剖重构

## 目标

Step19C Mid32 的 Q2 diffusion 在数值流形、梯度和 support 指标上通过，但人工视觉 FAIL；完整链的主要问题是
generated-low32 解剖漂移。Step19G 不再从随机噪声生成 Mid32，而把随机性集中在已通过审计的 Stage1 low16，
随后用确定性 16→32 配对 refiner 恢复中频结构。

## 核心改动

- 复用 Step19E oracle-PASS 的确定性边缘权重，结构严格兼容但输入尺度改为16→32。
- 真实 low16 分支使用真实 mid residual 和冻结自编码器的全MRI MAE/gradient/high-frequency/energy监督。
- Stage1 OOF-low16 分支只做同条件预测一致性，不对随机生成输入计算伪造的 paired-real误差。
- 输出始终投影到 Q2，因此 downsample 后严格保留输入 low16。
- 首轮只允许 fold0 的2 epoch、4 fit病例、2 heldout病例工程 smoke；不能据此声称质量提升。

## 当前数据边界

Step19G 不加载官方validation样本，也不使用它选择当前epoch；但 warm-start 权重和重构触发器来自此前
validation证据，因此未来质量声明必须使用新的外部或前瞻锁定 holdout。test 继续物理隔离。

## 唯一 smoke 命令

先同步更新后的 Step19F 与完整 Step19G 目录，然后运行：

```bash
cd "<PROJECT_ROOT>"
conda activate infants
RUN_NAME=step19g_mid32_deterministic_fold0_smoke MAX_FIT_CASES=4 MAX_HELDOUT_CASES=2 DEVICE=cuda bash code/ultra/19g_deterministic_mid32_refiner/run_19g_smoke.sh
```

完成后同步：

```text
code/ultra/19g_deterministic_mid32_refiner/outputs/step19g_mid32_deterministic_fold0_smoke/
```

不要直接运行正式五折训练。