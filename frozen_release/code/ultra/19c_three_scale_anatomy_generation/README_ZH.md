# Step19C：三级解剖条件 latent 生成

## 目标

Step19C 是独立于 Step19B 冻结结果的新实验。目标是在不改变 transfer autoencoder、不增加外部数据、不使用旧 test 调参的前提下，单独检验中间 `32^3` 尺度是否改善生成清晰度。

精确分解为：

```text
low16 = D4(z64)
mid_residual32 = D2(z64) - U2(low16)
low32 = U2(low16) + mid_residual32
high_residual64 = z64 - U2(low32)
z64 = U2(U2(low16) + mid_residual32) + high_residual64
```

合同要求：

```text
D2(mid_residual32) = 0
D2(high_residual64) = 0
```

## 为什么不是直接修改 Step19B

Step19B 的 low16 选择、模型、阈值和一次性测试已经冻结，不能根据 test 视觉结果切换尺度。Step19C 使用新 schema 和新目录，设计依据只绑定测试前的 train-only low16/low32 审计：

```text
low16 decoded MAE mean: 0.09205
low32 decoded MAE mean: 0.05155
low16 gradient ratio mean: 0.43466
low32 gradient ratio mean: 0.64374
```

这些值只表示确定性表示上限，不是生成质量结果。

## 数据边界

- 输入仅为 Step19B 物理排除 test 的 66 例 payload；
- 56 train 用于统计与训练；
- 10 validation 用于模型选择；
- Step19B 的 16 test 不得再次用于开发或选择；
- 后续正式泛化声明需要新的独立 holdout。

## 当前运行顺序

第一步构建三级 payload：

```bash
bash code/ultra/19c_three_scale_anatomy_generation/run_build_three_scale_dataset.sh
```

同步并检查构建结果后，第二步运行独立审计：

```bash
bash code/ultra/19c_three_scale_anatomy_generation/run_audit_three_scale_dataset.sh
```

只有审计状态为 `NUMERIC_PASS_READY_FOR_MID32_MODEL_SMOKE`，才允许实现和运行 `16->32` 中频残差生成器 smoke。

### Mid32 smoke 与正式输入门

本地已验证 smoke 与独立 smoke 审计通过；服务器仍需按同步顺序运行：

```bash
DEVICE=cuda \
RUN_NAME=step19c_mid32_q2_smoke \
bash code/ultra/19c_three_scale_anatomy_generation/run_mid32_smoke.sh
```

同步并检查 `outputs/step19c_mid32_q2_smoke/` 后，再运行：

```bash
RUN_NAME=step19c_mid32_q2_smoke \
bash code/ultra/19c_three_scale_anatomy_generation/run_mid32_audit_smoke.sh
```

smoke 审计 PASS 后，再运行正式输入链审计：

```bash
bash code/ultra/19c_three_scale_anatomy_generation/run_audit_mid32_formal_inputs.sh
```

该审计会重新验证 Step19B OOF、两个 validation seed、受试者顺序与哈希身份；不读取 Step19B final test。

正式训练脚本已经实现，但只有上述输入审计 PASS 后才可运行 `run_mid32_train.sh`。

## 计划中的生成阶段

```text
Stage1:   condition16 + noise -> low16（沿用已经验证的思想，不使用 test 选择）
Stage1.5: generated low16 + condition32 + noise -> Q2 residual32
Stage2:   generated low32 + condition64 + noise -> Q2 residual64
```

Stage1.5 和新 Stage2 必须重新训练。旧 Step19B Stage2 是 `low16 -> Q4 residual64`，不能直接移植为 `low32 -> Q2 residual64`。
