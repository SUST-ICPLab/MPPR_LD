# Step19B 一次性最终测试

Stage1 与 Stage2 已完成双 seed 验证晋级。本流程只允许对 16 个从未参与训练、调参和模型选择的测试病例执行一次。

## 科学约束

- 协议注册只读取 CSV 元数据，不读取测试 NIfTI、mask 或 latent tensor。
- 注册后禁止修改最终测试相关代码、阈值、模型、采样 seed、DDIM 或 CFG。
- `EXECUTION_STARTED.json` 写入后才允许首次访问测试影像；失败也不得删除目录后重跑。
- 禁止报告随机生成样本到某个真实测试 MRI 的配对 MAE、PSNR 或 SSIM。
- 数值审计与三视图人工审阅必须共同决定唯一的最终 PASS/FAIL。

## 第 1 步：注册不可变协议

```bash
bash code/ultra/19b_external_anatomy_generation/run_stage2_final_test_register.sh
```

确认 `final_test/STAGE2_FINAL_TEST_PROTOCOL.json` 的 `status` 为 `REGISTERED_BEFORE_TEST_ACCESS`，并确认清单包含 16 个 test subject。注册完成后先把结果同步回来检查，不要直接运行采样。

## 第 2 步：唯一一次采样

```bash
DEVICE=cuda SAMPLE_BATCH_SIZE=1 DATA_ROOT=data-new \
bash code/ultra/19b_external_anatomy_generation/run_stage2_final_test_sample.sh
```

采样会在解锁凭据写入后使用冻结 AE 对测试 MRI 做 deterministic `mu` 编码，再使用 56 个训练病例拟合的 parent normalization。不要重跑。

## 第 3 步：独立审计

```bash
DEVICE=cuda bash code/ultra/19b_external_anatomy_generation/run_stage2_final_test_audit.sh
```

检查 `STAGE2_FINAL_TEST_AUDIT_STATUS.txt` 与 `stage2_final_test_audit_summary.json`，并逐行审阅 sagittal、coronal、axial 三张 montage。

## 第 4 步：记录唯一结论

只有数值状态为 `NUMERIC_PASS_REQUIRES_FINAL_VISUAL_REVIEW` 且人工审阅通过时才能填 `PASS`：

```bash
DECISION=PASS REVIEWER="Jackey" \
NOTE="三视图已逐病例核对；整体脑形态、边界连续性、解剖支持匹配、病灶条件响应及样本多样性均符合冻结标准，未发现系统性伪影或越界结构。" \
bash code/ultra/19b_external_anatomy_generation/run_stage2_final_test_record_gate.sh
```

如数值或视觉失败，必须记录 `FAIL` 及真实原因，不得用测试结果调参后再次测试。
