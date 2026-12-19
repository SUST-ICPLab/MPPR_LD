# 外部 ADC/HIE 生成指令

此命令使用冻结的 Step19B/Step16C 生成链，只生成新 external holdout，不访问 BONBID test，不重新训练。

## 1. 先锁定 manifest

```bash
EXTERNAL_MANIFEST=/server/path/new_external_adc_manifest.csv \
DATASET_NAME=NEW_EXTERNAL_ADC_COHORT_LOCKED \
bash code/ultra/21_top_journal_validation/run_lock_external_holdout.sh
```

确认：

```text
code/ultra/21_top_journal_validation/locked_external_adc_20260804/EXTERNAL_HOLDOUT_LOCK.json
status=PASS
```

## 2. 设置冻结资产

下面的 hash 必须从服务器实际文件用 `sha256sum` 计算，不能复制占位值：

```bash
export EXTERNAL_MANIFEST=code/ultra/21_top_journal_validation/locked_external_adc_20260804/EXTERNAL_HOLDOUT_LOCKED_MANIFEST.csv
export LATENT_PAYLOAD=/server/path/step19b_multiscale_latents.pt
export STAGE1_CHECKPOINT=/server/path/promoted_stage1_seed20260730_best.pt
export STAGE1_SHA256=<sha256-of-stage1-checkpoint>
export STAGE2_CHECKPOINT=/server/path/promoted_stage2_seed20260732_best.pt
export STAGE2_SHA256=<sha256-of-stage2-checkpoint>
export AUTOENCODER_CHECKPOINT=/server/path/step19b_frozen_autoencoder.pt
export AUTOENCODER_SHA256=<sha256-of-autoencoder-checkpoint>
```

若使用已记录的 Step19B 资产，Stage2 训练 seed 应为 `20260732`，Stage1 训练 seed 应为已 promotion 的 seed；checkpoint 的 `test_used` 必须为 false。脚本会自行复核代码契约和 hash。

## 3. 生成外部样本

默认每个外部病例生成 5 个随机样本；正式顶刊评估建议先用 5 个 seed 完成 smoke，再锁定 8--10 个 seed 扩展。

```bash
SAMPLE_SEEDS=20260811,20260812,20260813,20260814,20260815 \
DEVICE=cuda SAMPLE_BATCH_SIZE=1 \
bash code/ultra/21_top_journal_validation/run_generate_external.sh
```

输出：

```text
code/ultra/21_top_journal_validation/outputs/external_adc_step16c_fixed_20260804/
  images/lesion_conditioned/*.nii.gz
  images/lesion_null/*.nii.gz
  annotations/*/*.nii.gz
  external_generated_manifest.csv
  generation_provenance.pt
```

如果目录已存在，脚本会拒绝覆盖；换一个新 `OUT_DIR`。

## 4. 生成后立即做数值审计

```bash
SYNTHETIC_MANIFEST=code/ultra/21_top_journal_validation/outputs/external_adc_step16c_fixed_20260804/external_generated_manifest.csv \
OUT_DIR=code/ultra/21_top_journal_validation/evaluation/external_adc_numeric_20260804 \
bash code/ultra/21_top_journal_validation/run_audit_generated.sh
```

预期状态：`PASS_NUMERIC_REQUIRES_VISUAL_REVIEW`。看到 `NUMERIC_FAIL` 时停止，不进入专家研究。

## 5. 后续评估

分布指标：

```bash
REAL_MANIFEST=/server/path/train_plus_external_holdout_manifest.csv \
SYNTHETIC_MANIFEST=code/ultra/21_top_journal_validation/outputs/external_adc_step16c_fixed_20260804/external_generated_manifest.csv \
bash code/ultra/21_top_journal_validation/run_distribution_metrics.sh
```

隐私：

```bash
REAL_MANIFEST=/server/path/train_plus_external_holdout_manifest.csv \
SYNTHETIC_MANIFEST=code/ultra/21_top_journal_validation/outputs/external_adc_step16c_fixed_20260804/external_generated_manifest.csv \
bash code/ultra/21_top_journal_validation/run_privacy_audit.sh
```

盲法专家材料：

```bash
REAL_MANIFEST=code/ultra/21_top_journal_validation/locked_external_adc_20260804/EXTERNAL_HOLDOUT_LOCKED_MANIFEST.csv \
SYNTHETIC_MANIFEST=code/ultra/21_top_journal_validation/outputs/external_adc_step16c_fixed_20260804/external_generated_manifest.csv \
bash code/ultra/21_top_journal_validation/run_prepare_reader_study.sh
```

## 6. 每阶段同步内容

每次只同步当前阶段目录，并等待审计后再运行下一阶段：

```text
1. EXTERNAL_HOLDOUT_LOCK.json + locked manifest
2. external_generated_manifest.csv + generation_provenance.pt
3. external_adc_numeric_20260804/
4. distribution output/
5. privacy output/
6. reader_study output（private key 不发给专家）
```

