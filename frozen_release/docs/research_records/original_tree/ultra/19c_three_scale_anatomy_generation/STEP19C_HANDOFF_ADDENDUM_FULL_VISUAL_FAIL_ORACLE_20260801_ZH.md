# Step19C full-chain 视觉 FAIL 与 oracle 诊断交接（2026-08-01）

本文件覆盖此前交接中“等待 High64 full visual review”的状态。

## 已确认结果

- Full validation numeric audit：`NUMERIC_PASS_REQUIRES_HIGH64_FULL_VISUAL_REVIEW`，`flags=[]`。
- 人工视觉结论：`FAIL`。同一条件下不同 replicate 的解剖和外观差异过大，High64 增加梯度能量但未可靠保持新生儿解剖。
- visual gate：`evaluation/step19c_high64_two_seed_full_val_gate/HIGH64_FULL_VISUAL_GATE.json`。
- visual gate SHA256：`4FA752F5EFE87C76FA60FB5F5B7A8E2720A66D576936013FF68B9BD6D87A774C`。
- gate 绑定 full sample payload SHA256：`6C65A4CFAEB2BB98C367784EF00B2A81E9361D5BE4B7829D11B10B3C55446C86`。
- `quality_claim_authorized=false`、`oracle_diagnostic_authorized=true`、`test_used=false`。
- 不得访问旧 test，不得继续增加 epoch，不得宣称 MRI 清晰度改善。

## 失败证据

- 同一条件内随机差异中位数 `0.8606862`，明显大于两个模型间差异中位数 `0.2685618`，说明随机采样主导输出。
- subject `014` 的 replicate support fraction 范围为 `0.2410`，soft Dice 从约 `0.613` 降至 `0.486`。
- subject `109` 两个 High64 seed 的病灶响应比均小于 1；subject `234` 有一个 seed 小于 1。
- High64 最终梯度约 `0.0331-0.0338`，高于 real-AE 中位数 `0.03027`；该结果可能是噪声/伪锐化，不能解释为真实细节恢复。

## 当前诊断问题

必须区分：

1. `true-low32 -> High64 -> MRI` 是否合理；
2. `generated-low32 -> only decode` 与 `generated-low32 + High64 -> MRI` 的差异。

判定规则：

- oracle true-low32 路径清晰而 full chain 差：Mid32 解剖漂移是主要瓶颈；
- oracle true-low32 路径也差：High64 自身失败；
- High64 只增加梯度但降低支持一致性：属于噪声/伪纹理，不是有效清晰度提升。

## 已新增代码

- `scripts/record_high64_full_visual_gate.py`
- `run_record_high64_full_visual_gate.sh`
- `scripts/sample_high64_oracle_validation.py`
- `scripts/audit_high64_oracle_comparison.py`
- `run_high64_oracle_diagnostic.sh`

Python 静态编译已通过。oracle 使用冻结的两个 High64 best checkpoint、相同 DDIM100/CFG1.0 和相同采样 seed，只读取 10 例 validation。

## 下一条服务器命令

同步新增代码与 `HIGH64_FULL_VISUAL_GATE.json` 后，只运行：

```bash
DEVICE=cuda \
bash code/ultra/19c_three_scale_anatomy_generation/run_high64_oracle_diagnostic.sh
```

完成后同步：

```text
code/ultra/19c_three_scale_anatomy_generation/samples/step19c_high64_oracle_true_low32_ddim100_g1p0/
code/ultra/19c_three_scale_anatomy_generation/evaluation/step19c_high64_oracle_diagnostic/
```

诊断目录将为每个 validation subject 输出：

- `per_subject_oracle/`：condition、real-AE、true-low32-only、四个 oracle High64 样本；
- `per_subject_full_chain/`：condition、real-AE、两个 generated-low32-only、对应四个 full-chain 样本；
- `oracle_comparison_metrics.csv`；
- `oracle_comparison_summary.json`。
