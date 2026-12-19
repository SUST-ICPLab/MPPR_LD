# Step19D 确定性 paired 高频 refiner 交接（2026-08-01）

## 当前结论

Step19C High64 stochastic diffusion 已因 full-chain 和 true-low32 oracle 均产生噪声而冻结。Step19D 已完成本地实现，目标是先验证确定性 paired 高频恢复的 oracle 上限，不允许降低 Step16C Stage2 的已验证质量。

## 已实现

```text
scripts/refiner_common.py
scripts/train_oracle_refiner.py
scripts/sample_oracle_validation.py
scripts/audit_oracle_validation.py
scripts/record_oracle_visual_gate.py
run_oracle_smoke.sh
run_oracle_train.sh
run_oracle_sample_val.sh
run_oracle_audit_val.sh
run_oracle_record_gate.sh
tests/test_step19d_core.py
README_ZH.md
```

模型输入为同病例 true-low32 和 64³ lesion/anatomy-support 条件，输出确定性 Q2 high64 residual。没有 diffusion timestep、DDIM、CFG 或随机采样噪声。输出层零初始化，loss 为 paired Charbonnier、residual gradient、全体积相关性和脑外抑制。

## 冻结证据合同

- Step19C 数据仅含 56 train + 10 validation，test 物理排除；
- 必须绑定 `FAIL_HIGH64_STOCHASTIC_STAGE` 诊断 gate；
- 必须绑定 Step16C seed20260727 validation PASS gate 和样本 payload；
- Step19C High64 不得增加 epoch；
- oracle 通过前不得使用 generated-low32 OOF；
- 任一非退化检查失败，保留 Step16C 并禁止晋级。

## 本地验证

```text
py_compile                         PASS
pytest                            3/3 PASS
真实冻结证据链                    PASS（56 train / 10 validation）
64³ base_channels=8 CPU forward  PASS，输出 [1,2,64,64,64]，Q2 max=0
真实 payload CPU backward         PASS（1病例/1 batch/1 epoch）
CLI import --help                 PASS
五个 Bash 入口 bash -n           PASS
test accessed                     false
```

本地运行时 smoke：

```text
outputs/_local_runtime_smoke_20260801
status=STEP19D_ORACLE_SMOKE_COMPLETE_NOT_QUALITY_EVIDENCE
best_selection_score=0.8236562609672546
quality_claim_authorized=false
test_used=false
```

该 1-batch 结果仅证明代码可运行，不用于模型选择或质量结论。

## 当前唯一授权的服务器命令

```bash
cd ~/Projects/Generation\ Learning
conda activate infants

RUN_NAME=step19d_oracle_smoke_seed20260738 \
EPOCHS=2 \
BATCH_SIZE=1 \
VAL_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=8 \
MAX_TRAIN_CASES=4 \
MAX_VAL_CASES=2 \
LIMIT_TRAIN_BATCHES=2 \
LIMIT_VAL_BATCHES=1 \
PATIENCE_EVALUATIONS=2 \
SEED=20260738 \
DEVICE=cuda \
bash code/ultra/19d_deterministic_paired_high_frequency_refiner/run_oracle_smoke.sh
```

运行后只同步：

```text
code/ultra/19d_deterministic_paired_high_frequency_refiner/
  outputs/step19d_oracle_smoke_seed20260738/
```

先审计 smoke 的 `training_history.json`、`run_contract.json`、`training_summary.json` 和 checkpoint，再决定是否授权第一个正式 seed。当前未授权 formal train、validation sample、audit、visual gate 或第二 seed。


## 2026-08-02 首个正式 seed 及三视图门禁结论

首个正式 FP32 seed 已完成并通过训练与 validation 张量审计：

```text
run=step19d_oracle_bc24_fp32_seed20260738
checkpoint SHA256=E93DEDCA63FBD3FF3B8E858A9D8CF215FF1B6F83528C0B9DF47D1959B7A375DC
validation payload SHA256=98C40B14A9DB097AA3E3CFC2CDF885A9727FFC92D578606597D35DE117576E86
paired latent MAE=0.091436；zero-residual MAE=0.201790；improvement=54.69%
per-case cosine min/median/max=0.755536 / 0.829657 / 0.879007
test_used=false
```

validation 解码审计包含 10 个病例、30 张 axial/coronal/sagittal 面板。Step19D 相比 true-low32-only 稳定恢复脑室、皮层和病灶边缘，人工检查未见随机噪声或结构断裂；但相对 real-AE 仍轻度平滑。预注册数值门禁为：

```text
status=NUMERIC_FAIL_RETAIN_STEP16C_BASELINE
real-AE gradient median=0.0302733
Step16C gradient median=0.0271087
Step19D gradient median=0.0268071
Step19D support MAE/Dice=0.219659 / 0.656804
Step16C support MAE/Dice=0.263068 / 0.625493
```

因此已正式写入：

```text
evaluation/step19d_oracle_bc24_fp32_seed20260738_val_gate/ORACLE_VISUAL_GATE.json
status=FAIL
numeric_status=NUMERIC_FAIL_RETAIN_STEP16C_BASELINE
next_step=retain_frozen_step16c_and_close_or_redesign_step19d
second_seed_authorized=false
test_access_authorized=false
test_used=false
```

FAIL 的含义是“oracle 高频恢复方向可行，但没有满足 Step16C 非退化清晰度地板”，不是 Step19D 产生噪声。当前禁止训练第二 seed、继续增加 Step19C High64 epoch、使用 generated-low32 OOF 或访问 test。Step16C Stage2 继续作为唯一生产质量地板；后续若继续，只能新建独立 Step19D-v2/19E，在训练前注册 decoded gradient/edge 约束，并保留本次失败证据。
