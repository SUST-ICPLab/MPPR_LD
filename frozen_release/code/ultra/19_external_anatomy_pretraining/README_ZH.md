# Step19：外部解剖预训练增强分支（Phase A）

## 1. 本阶段回答的问题

本目录只回答一个预注册问题：

```text
在保持输入网格 128x128x128、网络容量、BONBID 56/10/16 划分、
损失函数和优化参数不变时，dHCP/FeTA 的外部解剖预训练能否改善
BONBID ADC 的 validation 重建，尤其是病灶边界和局部 ADC 对比？
```

它不是最终的正常/病灶生成模型，也不直接把 T2w 当成 ADC 训练目标。只有本阶段通过双 seed 门禁后，才允许设计和当前生成主线的融合实验。

## 2. 科学合同

- dHCP：T2w + tissue/atlas mask，主要用于新生儿解剖表征。
- FeTA：胎儿 T2w + tissue mask，只作为有显式 domain 分支的辅助解剖数据。
- BONBID-HIE：ADC + lesion mask，只使用固定的 56 train / 10 validation；16 test 全程锁定。
- dHCP 的标签值为 0–87，FeTA 为 0–7。未提供可靠语义映射前，不宣称它们是相同组织类别；Phase A 只使用 `mask > 0` 的共同二值 anatomical support。
- 模型由 domain-specific image stem/head 和 shared anatomical encoder/bottleneck/decoder 组成。外部 T2w 不监督 ADC 输出强度。
- `scratch` 和 `transfer` 两臂仅初始化不同。评估脚本会检查关键超参数完全相同，否则拒绝比较。
- 年龄/胎龄字段当前缺失，因此 Phase A 不声明年龄可控。
- 当前 BONBID 82 例均有病灶，外部数据又是 T2w；因此本分支不能单独证明“同一 ADC 域内 lesion_state=0/1 切换”。严格的无病灶 ADC 声明仍需要同协议无病灶 ADC 对照或额外验证。

## 3. 目录产物

```text
audit/<contract_run>/
  canonical_manifest.csv
  dataset_contract.json
  file_audit.csv
  mask_label_audit.json
  duplicate_hashes.json

outputs/<run_name>/
  run_config.json
  training_history.json
  training_summary.json
  best.pt
  last.pt

evaluation/<run_name>/
  paired_case_metrics.csv
  numeric_audit.json
  paired_axial.png
  paired_coronal.png
  paired_sagittal.png
  TRANSFER_VISUAL_GATE.json
```

## 4. 服务器运行前检查

```bash
cd ~/Projects/Generation\ Learning

python - <<'PY'
import nibabel, numpy, PIL, torch
print("nibabel", nibabel.__version__)
print("numpy", numpy.__version__)
print("Pillow", PIL.__version__)
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
PY
```

缺包时只安装缺失项：

```bash
pip install nibabel Pillow
```

## 5. 第一步：正式数据合同审计

主线 GPU 训练结束后再执行，避免同时大量读取磁盘。`HASH_MODE=full` 会计算全部图像和 mask 的 SHA256，用于精确重复检查和溯源。

```bash
cd ~/Projects/Generation\ Learning

RUN_NAME=step19_contract_v1 \
HASH_MODE=full \
SEED=20260728 \
bash code/ultra/19_external_anatomy_pretraining/run_19_audit.sh
```

只有下面文件中 `status` 为 `PASS`、`errors=[]`，才能继续：

```text
code/ultra/19_external_anatomy_pretraining/audit/step19_contract_v1/dataset_contract.json
```

不要使用 `--overwrite` 掩盖失败。若审计失败，应先查看 `errors` 并修复数据合同。

## 6. 第二步：端到端 smoke test

Smoke 只验证代码、显存和文件链，不用于科研结论。

### 6.1 外部预训练 smoke

```bash
CONTRACT_RUN=step19_contract_v1 \
RUN_NAME=step19_external_pretrain_smoke \
EPOCHS=2 \
PATIENCE=2 \
BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 \
LATENT_CHANNELS=2 \
MAX_TRAIN_CASES=8 \
MAX_VAL_CASES=4 \
SEED=20260728 \
DEVICE=cuda \
bash code/ultra/19_external_anatomy_pretraining/run_19_pretrain.sh
```

### 6.2 两个微调臂 smoke

```bash
CONTRACT_RUN=step19_contract_v1 \
ARM=scratch \
RUN_NAME=step19_bonbid_scratch_smoke \
EPOCHS=2 PATIENCE=2 BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 LATENT_CHANNELS=2 SEED=20260728 DEVICE=cuda \
MAX_TRAIN_CASES=4 MAX_VAL_CASES=2 \
bash code/ultra/19_external_anatomy_pretraining/run_19_finetune.sh
```

```bash
CONTRACT_RUN=step19_contract_v1 \
PRETRAIN_RUN=step19_external_pretrain_smoke \
ARM=transfer \
RUN_NAME=step19_bonbid_transfer_smoke \
EPOCHS=2 PATIENCE=2 BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 LATENT_CHANNELS=2 SEED=20260728 DEVICE=cuda \
MAX_TRAIN_CASES=4 MAX_VAL_CASES=2 \
bash code/ultra/19_external_anatomy_pretraining/run_19_finetune.sh
```

### 6.3 配对评估 smoke

```bash
CONTRACT_RUN=step19_contract_v1 \
SCRATCH_RUN=step19_bonbid_scratch_smoke \
TRANSFER_RUN=step19_bonbid_transfer_smoke \
RUN_NAME=step19_transfer_ablation_smoke_val \
SEED=20260728 DEVICE=cuda \
bash code/ultra/19_external_anatomy_pretraining/run_19_evaluate.sh
```

Smoke 使用显式 `diagnostic_subset`，只检查少量病例。完成后不要记录正式 PASS，也不要把 smoke checkpoint 用于正式实验。正式命令不得设置 `MAX_TRAIN_CASES` 或 `MAX_VAL_CASES`。

## 7. 第三步：正式外部解剖预训练

```bash
CONTRACT_RUN=step19_contract_v1 \
RUN_NAME=step19_external_pretrain_seed20260728 \
EPOCHS=100 \
PATIENCE=20 \
BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=4 \
BASE_CHANNELS=24 \
LATENT_CHANNELS=2 \
LEARNING_RATE=0.0001 \
NUM_WORKERS=0 \
SEED=20260728 \
DEVICE=cuda \
RESUME=1 \
bash code/ultra/19_external_anatomy_pretraining/run_19_pretrain.sh
```

`BATCH_SIZE=1 + accumulation=4` 的有效 batch 为 4。先以此建立固定合同；不要在 scratch/transfer 两臂之间改变 batch、容量或学习率。若显存充足，可在正式实验开始前统一改成 `BATCH_SIZE=2, accumulation=2`，但所有正式臂必须完全一致。

## 8. 第四步：第一组受控微调消融（seed 20260728）

先运行 scratch：

```bash
CONTRACT_RUN=step19_contract_v1 \
ARM=scratch \
RUN_NAME=step19_bonbid_scratch_seed20260728 \
EPOCHS=100 PATIENCE=20 \
BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=4 \
BASE_CHANNELS=24 LATENT_CHANNELS=2 LEARNING_RATE=0.0001 \
SEED=20260728 DEVICE=cuda RESUME=1 \
bash code/ultra/19_external_anatomy_pretraining/run_19_finetune.sh
```

再运行 transfer：

```bash
CONTRACT_RUN=step19_contract_v1 \
PRETRAIN_RUN=step19_external_pretrain_seed20260728 \
ARM=transfer \
RUN_NAME=step19_bonbid_transfer_seed20260728 \
EPOCHS=100 PATIENCE=20 \
BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=4 \
BASE_CHANNELS=24 LATENT_CHANNELS=2 LEARNING_RATE=0.0001 \
SEED=20260728 DEVICE=cuda RESUME=1 \
bash code/ultra/19_external_anatomy_pretraining/run_19_finetune.sh
```

固定 validation 配对评估：

```bash
CONTRACT_RUN=step19_contract_v1 \
SCRATCH_RUN=step19_bonbid_scratch_seed20260728 \
TRANSFER_RUN=step19_bonbid_transfer_seed20260728 \
RUN_NAME=step19_transfer_ablation_seed20260728_val \
SEED=20260728 DEVICE=cuda \
bash code/ultra/19_external_anatomy_pretraining/run_19_evaluate.sh
```

## 9. 第五步：人工三视图门禁

先查看以下三张图的全部 10 例：

```text
evaluation/step19_transfer_ablation_seed20260728_val/paired_axial.png
evaluation/step19_transfer_ablation_seed20260728_val/paired_coronal.png
evaluation/step19_transfer_ablation_seed20260728_val/paired_sagittal.png
```

图像列固定为：原图、scratch、transfer、transfer 与原图绝对误差。确认脑轮廓、脑室/皮层结构、病灶边界/局部 ADC 对比及系统性伪影后记录。下面是 PASS 模板，`reviewer` 和 `note` 必须改成真实内容：

```bash
python code/ultra/19_external_anatomy_pretraining/scripts/record_transfer_gate.py \
  --evaluation-dir code/ultra/19_external_anatomy_pretraining/evaluation/step19_transfer_ablation_seed20260728_val \
  --decision PASS \
  --reviewer "jackey" \
  --note "逐例检查10例三视图；记录transfer相对scratch的结构、病灶边界和伪影结论。" \
  --brain-contour pass \
  --internal-structure pass \
  --lesion-fidelity pass \
  --artifact-check pass
```

任一项不通过就使用 `--decision FAIL` 并把对应项设为 `fail`；失败后停止，不运行第二 seed。

## 10. 第六步：第二组受控微调消融（seed 20260729）

第一 seed 正式 PASS 后，复用同一个冻结的外部预训练 checkpoint，只改变 BONBID 微调随机 seed。依次运行：

```bash
CONTRACT_RUN=step19_contract_v1 ARM=scratch \
RUN_NAME=step19_bonbid_scratch_seed20260729 \
EPOCHS=100 PATIENCE=20 BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=4 \
BASE_CHANNELS=24 LATENT_CHANNELS=2 LEARNING_RATE=0.0001 \
SEED=20260729 DEVICE=cuda RESUME=1 \
bash code/ultra/19_external_anatomy_pretraining/run_19_finetune.sh
```

```bash
CONTRACT_RUN=step19_contract_v1 PRETRAIN_RUN=step19_external_pretrain_seed20260728 \
ARM=transfer RUN_NAME=step19_bonbid_transfer_seed20260729 \
EPOCHS=100 PATIENCE=20 BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=4 \
BASE_CHANNELS=24 LATENT_CHANNELS=2 LEARNING_RATE=0.0001 \
SEED=20260729 DEVICE=cuda RESUME=1 \
bash code/ultra/19_external_anatomy_pretraining/run_19_finetune.sh
```

```bash
CONTRACT_RUN=step19_contract_v1 \
SCRATCH_RUN=step19_bonbid_scratch_seed20260729 \
TRANSFER_RUN=step19_bonbid_transfer_seed20260729 \
RUN_NAME=step19_transfer_ablation_seed20260729_val \
SEED=20260729 DEVICE=cuda \
bash code/ultra/19_external_anatomy_pretraining/run_19_evaluate.sh
```

然后按第 9 节模板，对 `step19_transfer_ablation_seed20260729_val` 记录第二个真实人工 gate。

## 11. 第七步：双 seed promotion

```bash
python code/ultra/19_external_anatomy_pretraining/scripts/promote_transfer_two_seeds.py \
  --seed-a-dir code/ultra/19_external_anatomy_pretraining/evaluation/step19_transfer_ablation_seed20260728_val \
  --seed-b-dir code/ultra/19_external_anatomy_pretraining/evaluation/step19_transfer_ablation_seed20260729_val \
  --output-path code/ultra/19_external_anatomy_pretraining/evaluation/STEP19_PHASE_A_TWO_SEED_PROMOTION.json
```

预注册 promotion 条件为：两个 seed 的 primary `lesion_l1` 均改善；每个 seed 至少 2/3 个病灶指标改善；global L1 恶化不超过 2%；support Dice 下降不超过 0.02；两次人工视觉 gate 均 PASS。

只有 promotion 文件为 `PROMOTED`，才进入生成模型融合设计。Phase A 仍不得访问 BONBID test。

## 12. OOM 与中断处理

- 中断后保持完全相同参数并设置 `RESUME=1`。
- 若 OOM，先保持有效 batch 不变，把 `BATCH_SIZE=1, accumulation=4` 作为基线；不要只改其中一个正式臂。
- 不要为追求好看的 validation 结果反复筛选 seed、容量或 checkpoint。
- 正式 run 名不得复用 smoke 名。
- 每次得到 audit、training、evaluation 或 promotion 新结果后，将对应 JSON 和三视图同步回本地，并更新 `STEP14C_HANDOFF_ZH.md`。
