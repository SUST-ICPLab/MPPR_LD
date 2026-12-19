# Step21 内部补充指标：服务器逐条指令

日期：2026-08-04

## 固定范围

- 生产基线冻结为 `Step16C Stage2`。
- 最终停止结论为 `STOPPED_NO_MEANINGFUL_PROMOTION_RETAIN_STEP16C`。
- 不访问 BONBID test，不训练或调节生成模型，不增加 epoch/seed。
- 不做独立外部泛化、专家盲审或下游分割。
- 每完成一条命令，先同步对应输出目录并审计，再运行下一条。

## 0. 上传后一次性准备

```bash
cd ~/Projects/Generation\ Learning
python -m pip install -r code/ultra/21_top_journal_validation/requirements.txt
python -m compileall -q code/ultra/21_top_journal_validation/scripts
chmod +x code/ultra/21_top_journal_validation/*.sh
```

## 1. 锁定内部 train+validation manifest

```bash
bash code/ultra/21_top_journal_validation/run_lock_internal_train_val.sh
```

同步并检查 `code/ultra/21_top_journal_validation/evaluation/step21_internal_manifest/`。
继续条件：状态必须为 `PASS_INTERNAL_TRAIN_VAL_LOCKED_TEST_EXCLUDED`，计数必须为
train=56、val=10、test_rows_written=0。

## 2. 冻结医学 3D AE 特征分布指标

该步仅推理，不训练。默认使用生成链冻结的 `step19b_bonbid_autoencoder.pt`。

```bash
DEVICE=cuda BOOTSTRAP=1000 \
bash code/ultra/21_top_journal_validation/run_medical_encoder_distribution.sh
```

同步并检查 `evaluation/step21_medical_encoder_distribution/`。主要产物是
`MEDICAL_ENCODER_DISTRIBUTION.json` 和 `MEDICAL_ENCODER_FEATURES.npz`。主分析单位是
56 个 source centroid，不是 112 个伪独立样本。该 AE 与生成链相关，因此只能写作 learned medical
sensitivity analysis。

## 3. 无分割网络的全局形态/拓扑审计

```bash
BOOTSTRAP=10000 \
bash code/ultra/21_top_journal_validation/run_morphology_topology.sh
```

同步并检查 `evaluation/step21_morphology_topology/`。这一步不训练或调用 segmentation model，
只审计全局前景支持域；不能表述为脑组织、脑室、皮层或病灶分割指标。

## 4. 内部 train-vs-validation 隐私筛查

```bash
SUBSAMPLE_REPEATS=2000 \
bash code/ultra/21_top_journal_validation/run_privacy_internal_val.sh
```

同步并检查 `evaluation/step21_privacy_internal_val/`。脚本同时使用 pooled proxy 和冻结医学 AE
特征；每次从排除已知 source 的 train 病例中抽取 10 例，与 10 例 validation 做等规模比较。
结果是 internal memorization screening，不是正式 membership attack benchmark 或 differential privacy 保证。

## 5. 两个生成变体的病例级稳定性

```bash
BOOTSTRAP=10000 \
bash code/ultra/21_top_journal_validation/run_two_variant_stability.sh
```

同步并检查 `evaluation/step21_two_variant_stability/`。只能称为 two-variant repeatability，
不能称为 5--10 seed robustness。

## 6. 最终内部补充结果闭合

```bash
bash code/ultra/21_top_journal_validation/run_compile_internal_supplement.sh
```

同步并检查 `evaluation/step21_internal_supplement_complete/`。最终状态应为
`COMPLETE_INTERNAL_SUPPLEMENT_EXTERNAL_AND_EXPERT_REMAIN_UNAVAILABLE`。

## 论文统计边界

- 医学特征指标：FID3D、KID3D、MMD、precision、recall、density、coverage；主结果按 56 个 source 聚类。
- 形态指标：前景体积分数、连通分量、最大分量比例、Euler 数、表面积代理、紧致度、左右对称、质心偏移；8 项比较做 Holm 校正。
- 稳定性和 counterfactual 指标：病例/source bootstrap 10,000 次，报告中位数、IQR、95% CI 和最差值。
- 随机生成不存在真实 paired target，禁止报告生成 MRI 对真实 MRI 的 paired PSNR/SSIM/MAE。
- 尚缺的最高等级证据只有独立 external ADC/HIE 泛化和专家盲审；本阶段按用户决定不实施。
