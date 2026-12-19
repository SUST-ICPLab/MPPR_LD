# Step19D 确定性 paired 高频 refiner

## 目的

本阶段不是继续 Step19C High64 diffusion，而是验证确定性 paired refiner 的 oracle 上限：

```text
true-low32 + anatomy/lesion/support condition
  -> deterministic Q2 high64 residual
  -> frozen transfer autoencoder
  -> MRI
```

Step16C Stage2 seed20260727 是强制非退化质量地板。Step19D 只有在同一 validation 病例的数值检查和三视图人工比较都不低于 Step16C 时才可晋级。

## 禁止事项

- 不访问或重跑任何 test；
- 不增加已失败 Step19C High64 diffusion 的 epoch；
- 不使用随机噪声生成 High64；
- oracle 通过前不接 generated-low32 OOF；
- smoke 不作质量结论；
- 禁止删除非空正式输出目录后重跑。

## 严格执行顺序

### 1. 当前唯一授权：smoke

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

同步 smoke 输出并审计后，才能授权第一个正式 seed。下列命令只是预登记顺序，当前不得提前运行。

### 2. 第一个正式 seed（等待 smoke 审计授权）

```bash
RUN_NAME=step19d_oracle_bc24_seed20260738 \
SEED=20260738 DEVICE=cuda \
bash code/ultra/19d_deterministic_paired_high_frequency_refiner/run_oracle_train.sh
```

### 3. validation 确定性推理（等待正式训练审计授权）

```bash
TRAIN_RUN=step19d_oracle_bc24_seed20260738 \
RUN_NAME=step19d_oracle_bc24_seed20260738_val \
DEVICE=cuda \
bash code/ultra/19d_deterministic_paired_high_frequency_refiner/run_oracle_sample_val.sh
```

### 4. Step16C 非退化审计（等待样本同步授权）

```bash
SAMPLE_RUN=step19d_oracle_bc24_seed20260738_val \
RUN_NAME=step19d_oracle_bc24_seed20260738_val_gate \
DEVICE=cuda \
bash code/ultra/19d_deterministic_paired_high_frequency_refiner/run_oracle_audit_val.sh
```

审计会生成 10 例 × 3 视图的 30 张逐病例 panel，每张同时显示 condition、real-AE-transfer、true-low32-only、Step19D、Step16C-e2e-v0 和 Step16C-e2e-v1。

只有第一个 seed 的 numeric 和人工 gate 都为 PASS，才授权第二 seed；两个 seed 均通过后才讨论 generated-low32 OOF。
