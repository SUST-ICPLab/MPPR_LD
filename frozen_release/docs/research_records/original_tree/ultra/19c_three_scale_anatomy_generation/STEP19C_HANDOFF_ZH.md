# Step19C 交接

## 状态

截至 2026-08-01，Mid32 五折 cross-fit、56例 generated-low32 OOF 和独立 numeric audit 均已完成。Audit 状态为 `NUMERIC_PASS_REQUIRES_MID32_OOF_VISUAL_REVIEW`，`flags=[]`。三视图显示 OOF-low32 仍平滑、不满足最终 MRI 清晰度，但相对 true-low32 未见系统性结构断裂、脑外泄漏、棋盘格或轮廓塌缩。当前只允许记录 intermediate OOF visual gate；正式 High64 仍未开始。

Mid32 正式 validation 的人工 gate 为 `FAIL`，原因是 low32 中间结果没有 high64 高频层；不得将其误称为最终 MRI，也不得采样第二 seed 规避失败。High64 smoke 只证明工程链可运行，正式训练继续由 OOF visual gate 锁定。

五折正式 checkpoint：

```text
fold0  EAED5AB05AE9EA528B0C476D4BCE1B3D69694BE5704FC69A57426358EE450CC8  45/11  4620/385
fold1  2B161D241ED436DACDE28C88FC6644530063A0FE51576F9A4C272FEF4BC4FC68  45/11  4620/385
fold2  CA866B321B2900B79C37AFCC8F1612793D3BAA1C5FB47442C4FAD9FB47530521  45/11  4620/385
fold3  1134407249C9E1CF74DE4B5892077FACEA9510A23E3FF49545A9594AA52C30D3  45/11  4620/385
fold4  979F2577E84F68D8624E2996C8272BCFF70D36B0EA0EE7DD3F3178E2EB049A47  44/12  4620/420
```

当前唯一服务器命令：

```bash
DECISION=PASS \
REVIEWER=YOUR_REVIEWER_ID \
NOTE='OOF-low32 intermediate gate passed without systematic collapse; high64 is not yet included.' \
bash code/ultra/19c_three_scale_anatomy_generation/run_record_mid32_oof_visual_gate.sh
```

已验收的 OOF payload SHA256 为 `438E416F02290AFC52BE306AA721938BF14855CEE72CABACB816809CB18B4CD6`。Numeric audit 中五折 manifold fraction 均为1.0，条件响应中位数13.3913，96.43%病例响应比大于1，generated-low32梯度中位数0.02277，support Dice中位数0.69493。记录 gate 后同步 `MID32_OOF_VISUAL_GATE.json`；在该文件验收前不要运行 High64。

## 冻结输入

```text
source payload:
code/ultra/19b_external_anatomy_generation/dataset/step19b_multiscale_latents.pt

SHA256:
D8F5F7EA1050164728096252E5E894A02D6066EBB979EC2E2070430CD9266DED

pre-test train-only scale audit SHA256:
76CC1A83496D4025BF3E43CF2A13A0CB02C0D9A99186CA2453142E0F21650954

pre-test scale visual gate SHA256:
49D402EC5F93614CC339A380F3294EEF212B85935DD05E7B7C37540C698B9D23
```

## 已实现文件

```text
scripts/three_scale_common.py
scripts/build_three_scale_dataset.py
scripts/audit_three_scale_dataset.py
scripts/mid32_common.py
scripts/train_mid32_residual.py                 # smoke-only
scripts/audit_mid32_smoke.py
scripts/mid32_formal_inputs.py
scripts/audit_mid32_formal_inputs.py
scripts/train_mid32_formal.py                   # formal, input-audit locked
scripts/mid32_crossfit_common.py
scripts/train_mid32_crossfit.py
scripts/run_mid32_crossfit_entry.py
scripts/export_mid32_oof.py
scripts/audit_mid32_oof.py
scripts/record_mid32_oof_visual_gate.py
run_build_three_scale_dataset.sh
run_audit_three_scale_dataset.sh
run_mid32_smoke.sh
run_mid32_audit_smoke.sh
run_audit_mid32_formal_inputs.sh
run_mid32_train.sh
run_mid32_crossfit_fold_safe.sh
run_mid32_export_oof.sh
run_mid32_audit_oof.sh
run_record_mid32_oof_visual_gate.sh
README_ZH.md
```

## 本地验证结果

```text
outputs/step19c_mid32_q2_smoke_local_cpu
SMOKE_AUDIT_PASS_READY_FOR_FORMAL_INPUT_INTEGRATION
q2_forward_max_abs: 3.820e-11

audit/mid32_formal_inputs_local_cpu
FORMAL_INPUT_PASS_READY_FOR_MID32_TRAINING
train OOF low16 MAE to true mean: 0.20228745
validation seed-A/B low16 MAE to true mean: 0.20214757 / 0.21669972
validation seed-A/B mutual MAE: 0.07021396
```

以上均为 train/validation-only 的管线审计，不是生成质量结论。

## 预期产物

```text
dataset/step19c_three_scale_latents.pt
dataset/build_summary.json
dataset/BUILD_STATUS.txt
audit/dataset_contract/audit_summary.json
audit/dataset_contract/three_scale_case_metrics.csv
audit/dataset_contract/AUDIT_STATUS.txt
```

## 下一门控

服务器先运行 Mid32 smoke，再运行 smoke audit；两者同步检查通过后运行正式输入审计。正式输入审计 PASS 后，才可按 seed 一次运行 `run_mid32_train.sh`。每个正式 seed 完成后必须先检查 training summary/checkpoint，再启动另一个 seed。

## 禁止事项

- 不得读取或引用 Step19B `final_test/samples` 和 `final_test/evaluation` 作为模型选择输入；
- 不得覆盖 Step19B checkpoint、promotion、protocol 或 final-test 证据；
- 不得直接复用 Step19B Stage2 checkpoint；
- 不得把确定性 low32 上限写成已经实现的生成质量；
- 不得在 Step19C 开发完成后返回旧 16 test 调参或复测。
