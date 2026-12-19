# Step14C 总交接补充：Step19D FP32 smoke 修正（2026-08-01）

首次服务器 Step19D smoke 的证据链和 test 隔离正确，但两个 epoch 的 prediction RMS、cosine、model/EMA 输出层权重均严格为 0，判定为 `SMOKE_RUNTIME_FAIL_ZERO_UPDATE`，不授权 formal。

梯度探针和本地对照确认 CUDA AMP 发生梯度溢出并跳过 optimizer step；FP32 可正常更新。已新增 `run_oracle_smoke_fp32.sh` 和 `run_oracle_train_fp32.sh`。修正后的本地 2-epoch smoke validation objective 从 0.820611 降至 0.816669，cosine 从 0.3542 升至 0.3921，prediction/target RMS 从 0.0013 升至 0.0017。

当前只授权新目录 `step19d_oracle_smoke_fp32_seed20260738` 的 FP32 smoke。详细审计见：

```text
code/ultra/19d_deterministic_paired_high_frequency_refiner/
  STEP19D_SMOKE_AUDIT_AND_FP32_CORRECTION_20260801_ZH.md
```
