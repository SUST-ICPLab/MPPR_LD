# Step19D 首次服务器 smoke 审计与 FP32 修正（2026-08-01）

## 首次服务器 smoke 结论

```text
run=step19d_oracle_smoke_seed20260738
status=SMOKE_RUNTIME_FAIL_ZERO_UPDATE
epochs=2
prediction_rms=0.0
cosine_similarity=0.0
model out.weight absmax=0.0
EMA out.weight absmax=0.0
test_used=false
```

数据、哈希、56/10 拆分、确定性模型和 test 隔离合同均正确，但 CUDA AMP 的 GradScaler 连续跳过 optimizer step。梯度探针显示初始输出卷积梯度很大；本地 FP32 运行可正常更新输出层，因此这是 AMP 数值路径失败，不是数据质量或模型目标失败。

该服务器 smoke 不授权 formal，也不作质量结论。不得覆盖或删除它。

## 修正

新增独立入口：

```text
run_oracle_smoke_fp32.sh
run_oracle_train_fp32.sh
```

修正 smoke 强制 `--no-amp`，并设 `ema_decay=0`，使两轮 smoke 的 validation 直接反映当前模型是否学习。正式训练也将使用 FP32，但恢复 `ema_decay=0.999`。

本地修正验证：

```text
epoch1 val_total=0.820611 cosine=0.3542 pred/target_rms=0.0013
epoch2 val_total=0.816669 cosine=0.3921 pred/target_rms=0.0017
result=nonzero update and decreasing validation objective
```

当前只授权新的 FP32 smoke，输出必须使用新目录 `step19d_oracle_smoke_fp32_seed20260738`。
