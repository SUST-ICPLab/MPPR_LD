# Step19C 当前主交接（2026-08-01）

## 1. 课题目标与不可突破的边界

- 目标：以新生儿 BONBID HIE 为样本，生成更清晰、解剖一致性更高的 MRI。
- Step19C 使用三级 latent 分解：`low16 -> low32 -> high64 -> z64 -> MRI`。
- Step14D 高分辨率 autoencoder、Step16C/16D、Step18、Step20、Step19 Phase A 与 Step19B 已闭合或冻结。
- Step19B 已使用过的 16 例 test 不得再次用于调参、模型选择或确认。
- 新的泛化结论必须使用新的 external holdout。

## 2. Mid32 已完成

- 五折 cross-fit 已全部完成，56 个 train subject 恰好覆盖一次；fit/heldout 无交集，validation/test 未参与 OOF 训练。
- OOF payload：`code/ultra/19c_three_scale_anatomy_generation/oof/step19c_mid32_crossfit_v1/mid32_train_oof_low32.pt`。
- OOF payload SHA256：`438E416F02290AFC52BE306AA721938BF14855CEE72CABACB816809CB18B4CD6`。
- OOF numeric audit：`NUMERIC_PASS_REQUIRES_MID32_OOF_VISUAL_REVIEW`，`flags=[]`。
- 人工 gate reviewer：`project_owner_manual_review_20260801`；状态：`PASS`。
- 有效 gate SHA256：`B54626F5F1AF87C324E665B96A43C71F2492B93A6E7D91B5D513E60904F7516C`。
- 该 PASS 只授权 High64 正式训练，不代表最终 MRI 清晰度已经通过。

## 3. High64 正式训练实现

- 训练主体：`code/ultra/19c_three_scale_anatomy_generation/scripts/train_high64_formal.py`。
- 受控入口：`code/ultra/19c_three_scale_anatomy_generation/scripts/train_high64_formal_entry.py`。
- 服务器 wrapper：`code/ultra/19c_three_scale_anatomy_generation/run_high64_formal_train.sh`。
- 必须调用 `run_high64_formal_train.sh`；不要调用旧的 `run_high64_train.sh`。
- 每个 epoch 精确混合 50% true-low32 与 50% leakage-free generated-low32 OOF，即 28/28。
- validation 使用 true-low32 的配对指标选择 checkpoint。
- 随机 generated-low32 不得被当成与真实 high64 target 配对的误差指标。
- 正式入口绑定数据集、OOF、人工 gate 和实现脚本哈希，且保持 `test_used=false`。

## 4. High64 seed 20260736 已完成训练

- 输出目录：`code/ultra/19c_three_scale_anatomy_generation/outputs/step19c_high64_q2_bc24_seed20260736/`。
- 状态：`HIGH64_FORMAL_TRAINING_COMPLETE_REQUIRES_VALIDATION_AUDIT`。
- 配置：base channels 24、time dim 128、diffusion timesteps 1000、batch size 1、gradient accumulation 4。
- 请求 400 epochs；patience=20，在 epoch 214 正常早停。
- 最佳 validation weighted projected v-MSE：`0.28159729689359664`，最佳 epoch 194。
- epoch 1：train `1.05856291949749`；validation `1.0332845807075501`。
- epoch 214：train `0.33004554201449665`；validation `0.3611992076039314`。
- 初审显示每个 epoch 均记录 28 generated-low32 + 28 true-low32。
- 合同 dataset SHA256：`2D22C9F35018FA27C10AB2EA46DBD7E75DEB9C59ECFCF2A524AAA95AD78DAF62`。
- 合同 OOF SHA256：`438E416F02290AFC52BE306AA721938BF14855CEE72CABACB816809CB18B4CD6`。
- 合同 gate SHA256：`B54626F5F1AF87C324E665B96A43C71F2492B93A6E7D91B5D513E60904F7516C`。
- 合同 `train_high64_formal.py` SHA256：`EDC410014E38BE4A1DD93050D3435013545214C03F7F1FFE94D48ED147A6E857`。
- 合同 `train_high64_formal_entry.py` SHA256：`3404FCCA9BD1036940AE38D463F22712AFF82B66D55CE819BAD12FD6A4486909`。
- `validation_used_for_checkpoint_selection=true`。
- `generated_validation_not_scored_as_paired=true`。
- `test_used=false`。

## 5. 当前尚未闭合的审计

训练自产 summary/contract 已初审，但系统权限服务两次拒绝了进一步的独立文件读取。因此新对话必须先完成：

1. 独立计算 `best.pt`、`final.pt`、数据集、OOF、gate 和两个训练脚本的实际 SHA256。
2. 把实际输入与实现哈希和上述合同值逐一比较。
3. 使用 PyTorch 只读打开 `best.pt`，确认 epoch=194、bc24/time128，并确认其 dataset/OOF/gate 绑定和 `test_used=false`。
4. 独立解析 214 条 `training_history.json`，确认所有 train/validation loss 有限且每轮严格 28/28。
5. 在上述检查完成前，不得直接启动第二个 seed。

## 6. 后续固定顺序

1. 闭合 seed `20260736` 独立审计。
2. 审计通过后，运行第二个 High64 seed `20260737`，配置不变，只改 seed/run name。
3. 审计第二个 seed，并比较双 seed 稳定性。
4. 实现并运行完整生成与解码：`generated low32 + generated high64 residual -> z64 -> frozen transfer AE -> MRI`。
5. 完成 validation 数值审计、三视图 montage 与人工 visual gate。
6. 不得把随机生成样本的 generated-to-real 误差解释为 paired reconstruction improvement。
7. 如需新的泛化结论，建立新的 external holdout；不得重访旧 16 例 test。

## 7. 当前进度判断

- Step19C 工程链路约完成 80%-85%。
- Mid32 已闭合；High64 seed1 已训练，但独立审计尚未闭合。
- 整个课题的数据审计和训练基础设施大部分完成。
- “最终 MRI 是否更清晰”仍未验证；High64 diffusion loss 下降不等价于解码 MRI 的视觉清晰度通过。

## 8. 新对话建议首条指令

```text
请先完整阅读 code/ultra/19c_three_scale_anatomy_generation/STEP19C_HANDOFF_CURRENT_20260801_ZH.md 和 code/ultra/14c_high_resolution_autoencoder/STEP14C_HANDOFF_CURRENT_20260801_ZH.md。先只读审计 step19c_high64_q2_bc24_seed20260736，独立复算 checkpoint、输入和实现哈希并检查 best.pt，不要直接启动第二个 seed，也不要访问旧 test。
```
