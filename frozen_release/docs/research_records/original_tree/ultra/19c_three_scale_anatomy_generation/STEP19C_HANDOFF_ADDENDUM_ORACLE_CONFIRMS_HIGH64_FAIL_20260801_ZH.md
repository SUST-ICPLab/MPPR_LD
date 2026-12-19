# Step19C oracle 诊断确认 High64 失败（2026-08-01）

本文件覆盖“等待 oracle 诊断结果”的旧状态。

## 结论

- oracle 采样 payload SHA256：`2611D379176ED843DAE119C82E90BA48253610DD2E572987A49D607FBC9AF7A5`。
- oracle/full-chain 共 60 张逐病例三视图已人工复核。
- 视觉诊断状态：`FAIL_HIGH64_STOCHASTIC_STAGE`。
- 诊断 gate：`evaluation/step19c_high64_oracle_diagnostic/HIGH64_ORACLE_VISUAL_DIAGNOSIS.json`。
- 诊断 gate SHA256：`0F17592E24C39B91E1E05AD9012388FDFE61D1D31C210405C2E5CA860FCC4181`。
- `oracle_true_low32_also_noisy=true`、`high64_stochastic_stage_failed=true`。
- Mid32 的既有视觉失败仍未解决，但 full-chain 失败不能只归因于 Mid32，因为 oracle true-low32 输入下 High64 仍主要生成噪声。
- 禁止继续增加当前 High64 diffusion 的 epoch；禁止访问旧 test；禁止质量声明。

## 数值解释

- `true-low32-only` 梯度中位数：`0.0216073`。
- `oracle true-low32 + High64` 梯度中位数：`0.0331802`。
- real-AE 梯度中位数：`0.0302733`。
- oracle 加入 High64 后 support Dice 从 `0.656482` 降至 `0.652772`。
- full-chain 加入 High64 后 support Dice 从 `0.670662` 降至 `0.664174`。
- 因此 High64 增加了超出 real-AE 的高频能量，但没有提高解剖支持一致性；人工复核确认这些高频主要是噪声/伪纹理。

## 下一阶段

- 已授权新阶段：`step19d_deterministic_paired_high_frequency_refiner`。
- 新阶段必须使用新目录和新 schema，不得覆盖 Step19C 负结果。
- 第一阶段只训练 paired `true-low32 -> true high64 residual` 的确定性 refiner，并通过 frozen transfer AE 增加 decoded MRI 梯度/结构损失。
- 先验证 oracle upper bound；oracle 清晰后再设计 generated-low32 域差异适配。
- 不再把随机 generated-low32 与真实 high64 target 当作随机扩散配对训练。
