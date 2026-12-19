# Step16D 正式合成集导出、质量控制与 Step18 接入

## 1. 科学定位

Step16C 已完成一次性 final test，并得到锁定的 `PASS`。Step16D 不再训练或选择生成模型，
只负责使用冻结模型从固定的 56 个训练病例导出正式合成数据、完成独立 QC，然后接入 Step18。

严格边界如下：

- 只允许 56 个 canonical train 病例作为条件源；
- 10 个 validation 病例不参与正式生成、筛选或 Step18 训练增强；
- 16 个 test 病例不再访问，不重跑 Step16C final test；
- 不允许根据 Step18 的结果反向挑选合成样本或修改生成模型；
- 两个晋级 Stage1 checkpoint 各生成一个变体，Stage2 固定使用晋级的 bc40 checkpoint；
- 有病灶和 lesion-null 分支使用配对噪声，减少条件比较中的随机噪声混杂。

正式产物为 224 个体数据：

| 分支 | 训练来源 | 每来源变体 | 数量 | 用途 |
|---|---:|---:|---:|---|
| lesion-conditioned | 56 | 2 | 112 | QC PASS 后可进入 Step18 主分析候选池 |
| lesion-null | 56 | 2 | 112 | 生成能力和预设消融，不进入主分割增强组 |

Step18 使用确定性的 balanced-cap，从 112 个合格有病灶候选中选择固定数量；如果其他主对照组
可用样本数为 28，则 `step16c` 也固定选 28 个。选择不读取 Step18 指标。

## 2. 运行前检查

在服务器执行：

```bash
cd ~/Projects/Generation\ Learning
conda activate infants

test -f code/ultra/16c_multiscale_latent_diffusion/final_test/evaluation/step16c_stage2_final_test_gate/STAGE2_FINAL_TEST_GATE.json
test -f code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_low16_seed20260724/checkpoints/best.pt
test -f code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_low16_seed20260725/checkpoints/best.pt
test -f code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage2_qres64_bc40_seed20260727/checkpoints/best.pt
test -f code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt
```

不要删除、覆盖或重新生成 `code/ultra/16c_multiscale_latent_diffusion/final_test/`。

## 3. 严格运行顺序

### 第一步：注册不可变协议

必须在生成前运行一次：

```bash
PYTHON_BIN=python \
bash code/ultra/16d_formal_synthetic_export/run_register_protocol.sh
```

预期输出：

```text
code/ultra/16d_formal_synthetic_export/protocol/FORMAL_SYNTHESIS_PROTOCOL.json
```

若该文件已存在，脚本会拒绝覆盖。这是预期的防误操作行为。

### 第二步：生成正式 train-only 数据

正式协议冻结为 FP32、DDIM100、`sample_batch_size=1`。这里的 batch size 是推理批大小，不是
训练 batch size；不要为了占满显存修改它，否则会破坏执行协议的一致性。

```bash
DEVICE=cuda \
SAMPLE_BATCH_SIZE=1 \
bash code/ultra/16d_formal_synthetic_export/run_generate_formal_set.sh
```

关键输出：

```text
code/ultra/16d_formal_synthetic_export/outputs/step16d_formal_train56_v1/
  formal_synthetic_latents.pt
  sampling_config.json
  generated_qc.csv
  RUN_RECEIPT.json
  generated_mri/lesion_conditioned/
  generated_mri/lesion_null/
  generated_masks/
```

此时 `generated_qc.csv` 中的 `qc_pass` 必须仍为 0，尚不可进入 Step18。

### 第三步：独立数值 QC 与全量三视图导出

```bash
DEVICE=cuda \
DISTANCE_BATCH_SIZE=4 \
bash code/ultra/16d_formal_synthetic_export/run_audit_formal_set.sh
```

审计需要依次解压并绘制 224 个体数据的三个平面，montage 阶段可能数分钟没有终端输出。
Pillow 的 `mode parameter is deprecated` 只是兼容性警告，不是失败，不要按 `Ctrl+C`。
可在另一个终端监控已完成页数：

```bash
watch -n 5 'find code/ultra/16d_formal_synthetic_export/evaluation/step16d_formal_train56_v1_gate/montages -type f -name "*.png" 2>/dev/null | wc -l'
```

如果明确因为 `Ctrl+C`/断电导致第一次审计中断，且尚无 audit summary、状态文件和 formal gate，
允许只删除不完整的审计派生目录后从第三步重跑。不得删除协议或正式样本目录：

```bash
AUDIT_DIR=code/ultra/16d_formal_synthetic_export/evaluation/step16d_formal_train56_v1_gate

if [ -e "$AUDIT_DIR/FORMAL_SYNTHETIC_GATE.json" ] || \
   [ -e "$AUDIT_DIR/formal_synthetic_audit_summary.json" ] || \
   [ -e "$AUDIT_DIR/FORMAL_SYNTHETIC_AUDIT_STATUS.txt" ]; then
  echo "[STOP] 检测到完整审计或 gate，禁止删除；先检查现有结果。"
else
  rm -rf -- "$AUDIT_DIR"
  DEVICE=cuda \
  DISTANCE_BATCH_SIZE=4 \
  bash code/ultra/16d_formal_synthetic_export/run_audit_formal_set.sh
fi
```

如果上述任一 `test ! -e` 失败，立即停止，不得删除目录，应先检查已有完整审计结果。

检查状态：

```bash
cat code/ultra/16d_formal_synthetic_export/evaluation/step16d_formal_train56_v1_gate/FORMAL_SYNTHETIC_AUDIT_STATUS.txt
```

只有以下结果才可继续：

```text
NUMERIC_PASS_REQUIRES_VISUAL_REVIEW
```

审计覆盖 finite、Q 子空间、low preservation、低频和残差近复制、分布范围、两变体多样性、
lesion/null 条件响应、解剖 support、图像梯度、强度、标签语义、几何和 56 个来源完整性。

### 第四步：人工检查全部 21 张 montage

目录：

```text
code/ultra/16d_formal_synthetic_export/evaluation/step16d_formal_train56_v1_gate/montages/
```

共有 3 个平面，每个平面 7 页；56 个病例的两个 lesion 变体和两个 null 变体全部展示。检查：

- 无空脑、断裂、棋盘格、条纹、明显脑外泄漏；
- 结构位置和 support 与条件一致；
- lesion 与 null 的差异主要位于病灶区域；
- 无严重过平滑、局部爆亮或强度塌缩；
- 两个变体不是完全相同的复制。

若全部通过，只记录一次 PASS：

```bash
DECISION=PASS \
REVIEWER="Jackey" \
NOTE="已检查全部21张三视图分页；未见阻断性伪影，病灶与null条件响应方向正确，批准进入Step18。" \
bash code/ultra/16d_formal_synthetic_export/run_record_formal_gate.sh
```

若存在阻断问题，使用 `DECISION=FAIL`。FAIL 后不能绕过 gate 使用样本，也不能根据 Step18 test
结果修补生成器。

### 第五步：构建固定 Step18 manifests

仅在正式 gate 为 PASS 后运行：

```bash
RUN_NAME=step18_step16c_final \
bash code/ultra/16d_formal_synthetic_export/run_build_step18_manifests.sh
```

检查：

```bash
cat code/ultra/18_downstream_validation/datasets/step18_step16c_final/build_summary.json
cat code/ultra/18_downstream_validation/datasets/step18_step16c_final/holdout/leakage_report.json
```

必须满足：

- `passed: true`；
- `real_only`、`traditional`、`copy_paste`、`step13`、`step16c` 五个主 manifest 全部存在；
- val=10、test=16，且均为真实病例；
- 四个增强组的 `synthetic_train` 完全匹配，当前预期均为 28；
- 没有 validation/test source 进入任何训练样本。

### 第六步：只做 Step18 smoke test

```bash
MANIFEST_RUN=step18_step16c_final \
RUN_NAME=step18_step16c_smoke_all5 \
EXPERIMENT_GROUPS=real_only,traditional,copy_paste,step13,step16c \
SEEDS=20260718 \
EPOCHS=2 \
PATIENCE=2 \
BATCH_SIZE=4 \
BASE_CHANNELS=8 \
STEPS_PER_EPOCH=64 \
DEVICE=cuda \
RESUME=0 \
bash code/ultra/18_downstream_validation/run_step18_experiments.sh
```

Smoke test 只确认五个正式比较组的数据可读、shape 正确、loss 可反传，不用于任何科研结论。Step18 的
实验合同要求 `real_only` 作为固定参考组，并要求最终比较使用完整五组。若 manifest 构建缺少任一组，
构建入口会直接失败；不得通过删除正式比较组绕过检查。

### 第七步：运行最终 Step18 主分析

```bash
MANIFEST_RUN=step18_step16c_final \
RUN_NAME=step18_primary_step16c_final \
EXPERIMENT_GROUPS=real_only,traditional,copy_paste,step13,step16c \
SEEDS=20260718,20260719,20260720 \
EPOCHS=200 \
PATIENCE=30 \
BATCH_SIZE=4 \
BASE_CHANNELS=8 \
STEPS_PER_EPOCH=64 \
DEVICE=cuda \
RESUME=1 \
bash code/ultra/18_downstream_validation/run_step18_experiments.sh
```

也可使用等价封装：

```bash
bash code/ultra/16d_formal_synthetic_export/run_step18_primary.sh
```

最终结果位于：

```text
code/ultra/18_downstream_validation/outputs/step18_primary_step16c_final/
code/ultra/18_downstream_validation/evaluation/step18_primary_step16c_final/
```

## 4. Step18 最终要回答的问题

主假设不是“随机生成图像与某一真实病例逐体素相似”，而是：在完全相同的真实 train/val/test、
分割网络、训练预算和随机种子下，加入 QC 合格的 Step16C 合成病灶样本是否改善真实 test 上的
Dice、Recall、Precision、HD95、小病灶 Recall 和大病灶 Dice。

必须同时报告三种结论：

1. `step16c` 相对 `real_only` 的效应大小、配对统计和多 seed 稳定性；
2. `step16c` 相对 traditional、copy-paste 和 Step13 的比较；
3. 若没有显著提升，也如实报告“生成质量已通过，但当前样本规模下未证明下游增益”。

## 5. 当前进度

截至 2026-07-27：

- Step14D 高分辨率 c2-s64 autoencoder：完成并通过；
- Step16C Stage1 双 seed、OOF、Stage2 bc40 双 seed晋级：完成；
- Step16C 一次性 final test：正式 PASS 且锁定；
- Step16D 正式导出/QC/Step18 接入代码：完成并通过本地协议与模型加载检查；
- Step16D 正式服务器生成：224 个 train-only 样本已完成；
- Step16D 独立数值审计：26/26 检查通过、`flags=[]`、224/224 样本通过数值 QC；
- Step16D 三平面 21 页全量人工复核与正式 gate：服务器已记录 `PASS`；
- Step18 修正版五组 manifests、泄漏审计与五组 smoke：完成并通过；
- Step18 最终五组、三 seed 下游验证：15/15 次完成，合同一致且数值有限；
- Step18 主结论：Step16C 未改善 Dice，并显著降低 recall 与小病灶 recall；
- 外部 dHCP/FeTA 增强分支：已规划，但不影响当前主线有效性，待主线结论后再启动。

按实验主线计算，当前完成度约为 **92%–95%**。Step14D、Step16C、Step16D 和冻结的 Step18 主实验均已
完成。科学结论必须表述为“生成质量通过，但当前 28 个 Step16C 合成样本的训练增强未证明 Dice 增益，
并出现 recall 代价”，不能宣称生成学习已经改善分割。剩余工作为补齐预设的 Step16C 对其他增强基线的
直接配对统计、冻结结果哈希/最终审计、论文图表与局限性整理；任何后续方法改进必须作为新实验分支，
不得依据本次 test 结果回调已锁定主线。

## 6. Step18 主线最终闭合包

正式15次训练完成后，使用只读 finalizer 补齐预设直接比较、证据哈希和最终审计：

```bash
bash code/ultra/18_downstream_validation/run_finalize_step18_primary.sh
```

默认输出：

```text
code/ultra/18_downstream_validation/evaluation/step18_primary_step16c_final_closure/
```

该入口不训练、不推理、不读取 NIfTI，只读取冻结的 manifest、Step16D gate、Step18 CSV/JSON 和 checkpoint
文件并计算哈希。它强制验证五组×三 seed、相同16例 test、统一训练合同、正常 early stopping、有限 history、
Step16D 正式 gate/21页 montage/latent/QC 哈希，以及原主统计的精确复算。补充 Holm 家族只包含此前声明的
Step16C 对 traditional、copy-paste、Step13 三组×六指标共18项直接比较，不重复包含 real-only 主比较。

闭合目录必须为空；已有任何文件时程序拒绝覆盖。只有状态为 `PASS_MAINLINE_CLOSED` 才能宣告路线一完成。
当前本地仍需从服务器同步最终五组 `datasets/step18_step16c_final/`、
`FORMAL_SYNTHETIC_GATE.json` 和门控后的 `generated_qc.csv`，同步前 finalizer 必须拒绝 PASS。
