# Step19F：train-only OOF High64 增益校准

Step19F 不训练新模型，也不修改 Step19E 权重。它只在56例 train-only Mid32 cross-fit OOF 输入上比较
固定增益 `0.70/0.80/0.90/1.00`，以冻结的 support 和 decoded-gradient 规则选择一个全局系数。

选择过程禁止读取 validation 和 test。只有 `CALIBRATION_PASS_READY_FOR_FROZEN_VALIDATION` 才允许把
`SELECTED_GAIN.json` 中的唯一系数应用到冻结 validation 一次；validation 结果不能反向修改系数。

```bash
TRAIN_RUN=step19e_edge_bc24_fp32_seed20260740 \
ORACLE_EVAL_RUN=step19e_edge_bc24_fp32_seed20260740_val_gate \
FULL_EVAL_RUN=step19e_edge_generated_low32_seed20260740_val_gate \
RUN_NAME=step19f_oof_gain_calibration_v1 \
BATCH_SIZE=1 DEVICE=cuda \
bash code/ultra/19f_train_only_oof_gain_calibration/run_19f_calibrate.sh
```

## 已完成结果（2026-08-02）

正式 train-only OOF 校准选中 `gain=1.0`。这与已完成的 Step19E frozen validation 完全等价，因此没有再次
推理。哈希绑定闭合位于
`evaluation/step19f_selected_gain_frozen_validation_v1/FROZEN_VALIDATION_CLOSURE.json`，状态为
`FROZEN_VALIDATION_FAIL_SELECTED_GAIN_EQUIVALENT_TO_STEP19E`。Step19F 没有晋级完整生成链；Step16C 仍是
生产质量地板，后续转向 Mid32/低频解剖生成重构。