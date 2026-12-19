# 服务器执行指令（逐条运行）

以下命令不训练、不访问旧 test、不调参。每条命令完成并审计输出后，才运行下一条。

## 0. 上传和依赖

上传整个目录：`code/ultra/21_top_journal_validation/`。

```bash
cd ~/Projects/Generation\ Learning
python -m pip install -r code/ultra/21_top_journal_validation/requirements.txt
python -m compileall -q code/ultra/21_top_journal_validation/scripts
chmod +x code/ultra/21_top_journal_validation/*.sh
```

## 1. 外部 ADC/HIE holdout 锁定（必须先准备新 CSV）

CSV 至少包含：`dataset,domain,subject_id,split,site,image_path,mask_path,image_type,mask_semantics`。所有 split 必须为 `external_holdout`。`DATASET_NAME` 使用新标签，不要与 CSV 原 dataset 字符串相同。

```bash
EXTERNAL_MANIFEST=/server/path/new_external_adc_manifest.csv \
DATASET_NAME=NEW_EXTERNAL_ADC_COHORT_LOCKED \
bash code/ultra/21_top_journal_validation/run_lock_external_holdout.sh
```

停止条件：`locked_external_adc_20260804/EXTERNAL_HOLDOUT_LOCK.json` 必须为 `status=PASS`。将该 JSON 和 manifest 做 SHA256 并冻结，不得再改。

## 2. 现有 224 张合成集数值审计

```bash
bash code/ultra/21_top_journal_validation/run_audit_generated.sh
```

预期：`PASS_NUMERIC_REQUIRES_VISUAL_REVIEW`。这一步不会把 conditioning mask 写成模型预测分割，也不会产生 quality promotion。

## 3. 分布代理指标

`REAL_MANIFEST` 必须是 `train + external_holdout` 的合并 manifest；不能把旧 test 改名。

```bash
REAL_MANIFEST=/server/path/train_plus_external_holdout_manifest.csv \
bash code/ultra/21_top_journal_validation/run_distribution_metrics.sh
```

产物：`DISTRIBUTION_METRICS.json`。它是 pooled-voxel proxy；顶刊正式版本还应使用冻结 3D 医学自监督 encoder 重跑 FID/KID/MMD/precision-recall。

## 4. 隐私/最近邻审计

```bash
REAL_MANIFEST=/server/path/train_plus_external_holdout_manifest.csv \
bash code/ultra/21_top_journal_validation/run_privacy_audit.sh
```

产物：`PRIVACY_AUDIT.json`、`PRIVACY_NEAREST_NEIGHBOR.csv`。该结果是 screening，不是 differential privacy 保证。

## 5. 专家盲法材料

```bash
REAL_MANIFEST=/server/path/locked_external_adc_20260804/EXTERNAL_HOLDOUT_LOCKED_MANIFEST.csv \
N_REAL=30 N_SYNTHETIC=30 REPEAT_FRACTION=0.20 SEED=20260804 \
bash code/ultra/21_top_journal_validation/run_prepare_reader_study.sh
```

给专家系统：`reader_study_20260804/READER_BLINDED_MANIFEST.csv`。  
仅分析者保留：`READER_PRIVATE_KEY.csv`，不得交给专家。

专家评分：脑轮廓、内部解剖、纹理、病灶一致性，1--5 分；至少 3 名 reader，20% 重复样本。分析 ICC(2,k)、Fleiss kappa、reader-random-effects mixed model。

## 6. 固定生成参数

任何外部评估样本必须由冻结 Step16C Stage2 产生：

```text
Stage1 DDIM=100, guidance=1.5
Stage2 DDIM=100, guidance=1.0
5 个预注册 generation seeds
不在 external holdout 上选 checkpoint、epoch、guidance 或病例
```

## 7. 论文统计规范

病例级聚合；bootstrap 10,000 次；配对 permutation 10,000 次；预注册 primary endpoint；Holm/BH 多重校正；报告效应量和 95% CI。随机生成没有 paired target 时，禁止 paired MAE/PSNR/SSIM。
