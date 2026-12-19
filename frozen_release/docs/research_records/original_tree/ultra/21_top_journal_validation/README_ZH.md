# 顶刊补充验证流水线

本目录只做评估和审计，不重新训练 Step16C/Step19G，不读取旧 test 进行调参。

## 1. 服务器依赖

```bash
cd ~/Projects/Generation\ Learning
python -m pip install -r code/ultra/21_top_journal_validation/requirements.txt
python -m compileall -q code/ultra/21_top_journal_validation/scripts
```

## 2. 准备新 external ADC/HIE manifest

将新队列整理为 CSV，至少包含：

```text
dataset,domain,subject_id,split,site,image_path,mask_path,image_type,mask_semantics
NEW_ADC_COHORT,external_adc,EXT001,external_holdout,SITE_A,<path>,<path>,ADC,lesion_binary
```

所有 `split` 必须是 `external_holdout`。不要把任何已经出现在 BONBID/dHCP/FeTA canonical manifest 的病例放入新表。

锁定命令：

```bash
python code/ultra/21_top_journal_validation/scripts/lock_external_manifest.py \
  --manifest /server/path/new_external_adc_manifest.csv \
  --forbidden-manifest code/ultra/19_external_anatomy_pretraining/audit/step19_contract_v1/canonical_manifest.csv \
  --out-dir code/ultra/21_top_journal_validation/locked_external_adc_20260804 \
  --dataset-name NEW_EXTERNAL_ADC_COHORT \
  --site-column site
```

只有 `EXTERNAL_HOLDOUT_LOCK.json` 为 `PASS` 才能继续。该文件生成后，不能再修改 manifest。

## 3. 对现有 Step20 224 张数据做数值审计

这一步只检查文件、shape、有限值、annotation 语义和 lesion-null/conditioned 一致性，不把 conditioning mask 误写成模型预测分割。

```bash
python code/ultra/21_top_journal_validation/scripts/audit_generated_dataset.py \
  --manifest code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv \
  --out-dir code/ultra/21_top_journal_validation/evaluation/step20_v1_numeric
```

预期：`PASS_NUMERIC_REQUIRES_VISUAL_REVIEW`。这不是新的模型质量 promotion。

## 4. 分布代理指标

为避免把切片当独立样本，脚本按 3D 病例计算固定 pooled voxel/histogram/gradient proxy。顶刊正式稿建议再用冻结 3D 医学自监督 encoder 重复一遍。

```bash
python code/ultra/21_top_journal_validation/scripts/distribution_metrics.py \
  --real-manifest code/ultra/19_external_anatomy_pretraining/audit/step19_contract_v1/canonical_manifest.csv \
  --synthetic-manifest code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv \
  --out-dir code/ultra/21_top_journal_validation/evaluation/step20_v1_distribution \
  --max-real 56
```

随机生成样本没有 paired target，禁止使用 paired MAE/PSNR/SSIM。

## 5. 最近邻隐私审计

需要一个 real manifest 同时包含 `split=train` 和 `split=external_holdout`。若尚无外部 holdout，不得把 validation/test 改名绕过检查。

```bash
python code/ultra/21_top_journal_validation/scripts/privacy_nearest_neighbor.py \
  --synthetic-manifest code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv \
  --real-manifest /server/path/locked_external_adc_20260804/EXTERNAL_HOLDOUT_LOCKED_MANIFEST.csv \
  --out-dir code/ultra/21_top_journal_validation/evaluation/step20_v1_privacy
```

这只是 nearest-neighbor screening，不是 differential privacy 保证。正式论文应预注册阈值并补 membership-inference 分析。

## 6. 专家盲法材料

```bash
python code/ultra/21_top_journal_validation/scripts/prepare_reader_study.py \
  --real-manifest /server/path/locked_external_adc_20260804/EXTERNAL_HOLDOUT_LOCKED_MANIFEST.csv \
  --synthetic-manifest code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv \
  --out-dir code/ultra/21_top_journal_validation/reader_study_20260804 \
  --n-real 30 --n-synthetic 30 --repeat-fraction 0.20 --seed 20260804
```

把 `READER_BLINDED_MANIFEST.csv` 给读者系统，把 `READER_PRIVATE_KEY.csv` 保存在分析者处，不得交给读者。推荐 3 名专家；每例评价脑轮廓、内部解剖、纹理、病灶一致性 1--5 分，并进行 ICC/Fleiss kappa/mixed-effects 分析。

## 7. 固定生产采样参数

所有补充评估统一使用已通过 Step20 gate 的 baseline：

```text
Stage1 DDIM=100, guidance=1.5
Stage2 DDIM=100, guidance=1.0
Step16C Stage2 checkpoint frozen
generation seeds pre-registered before external evaluation
```

不要在 external holdout 上选择更好的 guidance、epoch、checkpoint 或视觉病例。

## 8. 运行顺序

```text
1. lock_external_manifest.py
2. freeze/hash the locked manifest
3. generate with frozen Step16C and fixed parameters
4. audit_generated_dataset.py
5. distribution_metrics.py
6. privacy_nearest_neighbor.py
7. prepare_reader_study.py
8. external downstream segmentation only after the above gates pass
```

