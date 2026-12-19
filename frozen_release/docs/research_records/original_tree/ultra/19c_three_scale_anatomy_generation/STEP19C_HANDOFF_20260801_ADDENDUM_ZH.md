# Step19C 交接补充（2026-08-01）

## Mid32 OOF gate

- `MID32_OOF_VISUAL_GATE.json` 已用稳定审核代号 `project_owner_manual_review_20260801` 重新记录。
- gate SHA256：`B54626F5F1AF87C324E665B96A43C71F2492B93A6E7D91B5D513E60904F7516C`。
- gate 状态为 `PASS`，且 `high64_formal_training_authorized=true`。
- OOF payload、numeric audit 与三张 montage 的绑定哈希均未改变。
- 该 PASS 只授权 High64 正式训练，不代表最终 MRI 清晰度已经通过。

## High64 正式训练

- 已实现 `scripts/train_high64_formal.py` 与受控入口 `scripts/train_high64_formal_entry.py`。
- 服务器只应调用 `run_high64_formal_train.sh`。
- 每个训练 epoch 精确混合 50% true-low32 与 50% leakage-free generated-low32 OOF。
- validation 使用 true-low32 配对指标选择 checkpoint。
- 随机 generated-low32 与真实 high64 target 不构成配对，因此不把 generated validation loss 当成配对质量指标。
- 最终结果必须完整采样、解码并通过三视图人工 gate。
- Step19B 的 16 例旧 test 继续物理隔离，不得用于本阶段调参或确认。

## 当前状态和后续顺序

- High64 第一个正式 seed `20260736` 尚未运行。
- seed 20260736 完成并同步后，必须先审计训练合同、loss、checkpoint 哈希与 50/50 计数。
- 审计通过后才运行 seed `20260737`。
- 两个 seed 完成后，执行完整 `low32 + high64 residual -> z64 -> MRI` 解码。
- 随后完成 validation 数值审计和三视图人工 gate。
- 新的泛化结论必须使用新的 external holdout。
