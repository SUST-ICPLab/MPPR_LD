# Step19D FP32 smoke 审计 PASS（2026-08-01）

正式同步并审计：

```text
outputs/step19d_oracle_smoke_fp32_seed20260738
```

结果：

```text
status=STEP19D_ORACLE_SMOKE_COMPLETE_NOT_QUALITY_EVIDENCE
epochs_completed=2
best_epoch=2
best_selection_score=0.8141071200370789
checkpoint_sha256=9B671DE4EE374C74073915A3100AF8697F04FCD9B8C0F1A7330D73EF59ABAD16
deterministic_output=true
stochastic_sampling=false
test_access_authorized=false
test_used=false
```

训练有效性：

```text
validation total:             0.818205 -> 0.814107
validation cosine:            0.378234 -> 0.417694
validation paired raw MAE:    0.221754 -> 0.221696
validation prediction RMS:    0.000568 -> 0.000725
model out.weight absmax:      0.0003043174
EMA out.weight absmax:        0.0003043174
all checked weights finite:   true
```

结论：修正后的 FP32 optimizer/EMA 路径能够真实更新，smoke 运行时门禁 PASS。该结果不构成质量证据，不授权 sample/test。现只授权第一个正式 seed：`step19d_oracle_bc24_fp32_seed20260738`。

正式训练必须使用 FP32、base_channels=24、seed20260738 和全量 56 train/10 validation；不得设置 case/batch limit，不得访问 test。完成并同步训练输出后，先审计曲线和 checkpoint，再决定是否授权 validation 推理。
