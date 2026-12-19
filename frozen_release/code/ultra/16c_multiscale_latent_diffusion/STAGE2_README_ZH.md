# Step16C Stage 2：严格 Q 投影的 64³ residual diffusion

## 1. 当前授权边界

Stage 1 双种子、五折 train-only cross-fitting、56例 OOF low、独立 numeric audit 和 OOF visual gate
均已 PASS。`OOF_VISUAL_GATE.json` 正式授权：

```text
next_authorized_stage = stage2_residual_implementation_and_validation
stage2_authorized     = true
test_access_authorized= false
test_used             = false
```

因此现在只允许 Stage 2 的 smoke、两个正式 seed 训练、固定10例 validation 采样、numeric/visual gate
和双种子 promotion。16例 test 与 Step18 继续禁止。

## 2. 科学合同

Stage 2 不生成新的低频脑形，只生成冻结低频条件下的高频残差：

```text
D = avg_pool3d(kernel=4,stride=4)
U = nearest repeat-interleave(factor=4)
Q = I - U D

low      : 2×16³
residual : 2×64³
parent   = U(low) + residual
D(residual) = 0
D(parent)   = low
```

以下对象在训练和采样中始终投影到 `Q`：

- residual target；
- Gaussian noise，并乘 `sqrt(64/63)` 恢复单位边际方差；
- 网络的 v prediction；
- DDIM 的 clean/noise estimate；
- 每一个 DDIM 反向步和最终 residual。

这使 Stage 2 在代数上无法改写 Stage 1 的16³块均值。

训练 low 条件按预注册期望比例混合：

```text
50% true low
50% leakage-free OOF low
```

OOF low 是同条件随机生成，不是真实病例的配对预测。它与真实 residual 联合训练是为了提升 Stage 2
对生成 low 分布的鲁棒性，不能据此报告配对 PSNR/SSIM/MAE。

模型输入：

```text
noisy Q-residual                 2×64³
globally normalized low, U到64³ 2×64³
lesion_fraction                 1×64³
lesion_presence                 1×64³
anatomical_support_fraction     1×64³
```

默认正式配置：

```text
architecture              = full-volume 3D U-Net, 64→32→16→8
base channels             = 40
bottleneck attention      = 8³
physical batch            = 1
gradient accumulation     = 4
effective batch           = 4
epochs                    = 400
validation interval       = 10 epochs
early-stop patience       = 20 evaluations
optimizer                 = AdamW, lr=1e-4
EMA                       = 0.999
prediction                = v
diffusion steps           = 1000 cosine
formal sampler            = projected DDIM100, CFG1.0, FP32
formal training seeds     = 20260726, 20260727
```

上述正式参数不仅写在 Bash 中，也由 Python 训练入口逐项强制校验；使用 `--formal` 时，任何 seed、epoch、batch、accumulation、通道数、优化器、dropout、validation 或确定性设置的偏离都会在训练前报错。`base_channels=40` 来自预先冻结的 train-only 容量规则：真实 AdamW step 峰值 allocated/reserved 为 `0.782/1.092 GiB`，Q误差最大 `5.51e-7`，且没有访问 validation/test。容量已经从原24增加到40；为控制56例小数据上的过拟合风险，不继续按空闲显存追大模型。

loss 在 lesion、support 和 support boundary 处加权。物理 batch 1 是因为这里训练完整 `2×64³` 3D
体积，不等于 Step18 的小网络 batch 1；梯度累积4保证有效 batch 4。两个正式 seed 必须使用完全相同
配置，不能一个 seed 改 batch/通道数后再比较。

## 3. 第一步：只运行 smoke

```bash
cd ~/Projects/Generation\ Learning
conda activate infants

DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_smoke.sh
```

预期输出：

```text
code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage2_qres64_smoke
```

smoke 只验证完整 evidence chain、一次前后向、Q 投影、validation 和 checkpoint；不代表质量。完成后先
检查 `training_summary.json` 和显存，再开始正式 seed。不要通过 smoke 结果调 sampler。

### 3.1 已完成的 train-only 容量探针

原 `base_channels=24` 实际显存占用偏低，因此已按预注册规则用 train split 完成一次 `base_channels=40` 容量探针。它未访问 validation/test，不产生可用于质量比较的 checkpoint，只测量一次真实 AMP 前后向、AdamW 状态、参数量、CUDA 峰值和 Q 误差。复现命令：

```bash
BASE_CHANNELS=40 \
BATCH_SIZE=1 \
DEVICE=cuda \
OUTPUT_NAME=base40_bs1 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_capacity_probe.sh
```

输出：

```text
code/ultra/16c_multiscale_latent_diffusion/audit/stage2_capacity/base40_bs1.json
```

结果状态为 `CAPACITY_PROBE_PASS_NO_VALIDATION_OR_TEST_USED`；模型含 `12,003,834` 个可训练参数，AdamW状态完整，peak allocated/reserved为 `0.782/1.092 GiB`，最大Q误差为 `5.51e-7`。它满足预先冻结的全部规则，因此两个正式seed现统一冻结为 `base_channels=40`。Step14D、Stage1和五折OOF都是冻结输入，不需要重训。空闲显存不再作为继续增大模型的理由。

## 4. 正式 seed 20260726

### 4.1 训练

```bash
SEED=20260726 \
RUN_NAME=step16c_stage2_qres64_bc40_seed20260726 \
EPOCHS=400 \
PATIENCE=20 \
BATCH_SIZE=1 \
VALIDATION_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=4 \
BASE_CHANNELS=40 \
DEVICE=cuda \
RESUME=0 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_train.sh
```

中断后只将 `RESUME=0` 改为 `RESUME=1`，其他参数必须完全相同。

训练完成状态必须是：

```text
TRAINING_COMPLETE_REQUIRES_ORACLE_AND_END_TO_END_GATES
```

训练/固定 validation loss 只能选择 checkpoint，不能证明生成成功。

### 4.2 固定 validation 采样

```bash
SEED=20260726 \
DEVICE=cuda \
SAMPLE_BATCH_SIZE=1 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_sample_val.sh
```

每个10例 validation 病例生成：

- 2个 true-low + generated-residual oracle 样本；
- 4个 generated-low + generated-residual 端到端样本；
- 1个固定 low/固定噪声的 lesion-null residual 反事实。

正式采样固定 DDIM100、CFG1.0、FP32，不允许先看结果再调。

### 4.3 独立 audit

```bash
SEED=20260726 \
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_audit_val.sh
```

检查：

```bash
cat code/ultra/16c_multiscale_latent_diffusion/evaluation/step16c_stage2_qres64_bc40_seed20260726_val_gate/STAGE2_AUDIT_STATUS.txt
```

只有以下状态才进入人工复核：

```text
NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW
```

需要同步到本地：

```text
stage2_audit_summary.json
stage2_condition_response_metrics.csv
stage2_decoded_metrics.csv
stage2_sagittal.png
stage2_coronal.png
stage2_axial.png
```

三视图每行列顺序：

```text
condition | true-full | true-low-only | oracle+Qres | generated-low-only | end-to-end+Qres
```

必须同时确认 oracle 和端到端图没有空脑、断裂、脑外高亮、棋盘/条纹、结构塌缩；并确认 residual
确实增加合理边界/纹理，而不是只增加噪声。numeric PASS 之前或人工判定之前禁止记录 PASS。

### 4.4 人工 gate

只有 Codex 明确给出 NOTE 和 PASS 后才运行：

```bash
SEED=20260726 \
DECISION=PASS \
REVIEWER='jackey+Codex' \
NOTE='必须使用届时基于真实三视图写出的完整结论，禁止占位文本' \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_record_gate.sh
```

## 5. 正式 seed 20260727

seed 20260726 的正式 gate PASS 后，按完全相同顺序运行：

```bash
SEED=20260727 \
RUN_NAME=step16c_stage2_qres64_bc40_seed20260727 \
EPOCHS=400 \
PATIENCE=20 \
BATCH_SIZE=1 \
VALIDATION_BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=4 \
BASE_CHANNELS=40 \
DEVICE=cuda \
RESUME=0 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_train.sh
```

然后依次运行：

```bash
SEED=20260727 DEVICE=cuda SAMPLE_BATCH_SIZE=1 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_sample_val.sh

SEED=20260727 DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_audit_val.sh
```

人工 gate 仍必须等待实际结果复核。

## 6. 双种子 promotion

两个独立 Stage 2 gate 都正式 PASS 后：

```bash
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_promote_two_seeds.sh
```

输出：

```text
code/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE2_TWO_SEED_PROMOTION.json
```

promotion 使用预注册的 mixed true/generated-low validation denoising score，在两个已经人工 PASS 的 seed
中选择较低者作为最终候选。它仍保持：

```text
test_access_authorized = false
test_used              = false
```

下一步必须先冻结阈值并注册“一次性 final test protocol”，之后才能解锁16例 test。不得从 test 返回调参。

## 7. 当前禁止事项

- 禁止复用 Step16B diffusion 权重；
- 禁止让 Stage 2 输出逃离 `Q`；
- 禁止只用 true low 训练；
- 禁止把 OOF low 当作真实病例配对预测；
- 禁止用随机生成对真实病例报告 paired MAE/PSNR/SSIM；
- 禁止在 seed 间改变模型、batch、accumulation、epoch或 sampler；
- 禁止 numeric/visual gate 前写 PASS；
- 禁止访问 test 或进入 Step18。

## 8. base24与base40受控容量消融

已经完成的 `base_channels=24, seed=20260726` 不删除、不覆盖。它可与新的
`base_channels=40, seed=20260726` 做一次探索性容量消融，但这不会改变预注册的base40主线，
也不能替代base40的第二个正式seed。

比较时唯一允许改变的是 `base_channels`。两边固定：训练seed `20260726`、最大400 epochs与相同早停合同、physical/effective
batch `1/4`、相同10例validation、DDIM100、CFG1.0、FP32、相同oracle/end-to-end采样seed。

先为归档base24采样。`ARCHIVED_BASE24=1` 只对白名单中的旧base24正式合同及其精确代码哈希放行：

```bash
ARCHIVED_BASE24=1 \
RUN_NAME=step16c_stage2_qres64_seed20260726 \
SAMPLE_NAME=step16c_stage2_qres64_bc24_seed20260726_val_ddim100_g1p0_ablation \
SEED=20260726 \
DEVICE=cuda \
SAMPLE_BATCH_SIZE=1 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_sample_val.sh
```

再审计base24：

```bash
ARCHIVED_BASE24=1 \
RUN_NAME=step16c_stage2_qres64_seed20260726 \
SAMPLE_NAME=step16c_stage2_qres64_bc24_seed20260726_val_ddim100_g1p0_ablation \
AUDIT_NAME=step16c_stage2_qres64_bc24_seed20260726_val_gate_ablation \
SEED=20260726 \
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_audit_val.sh
```

base40训练完成后，使用默认严格入口采样和审计：

```bash
RUN_NAME=step16c_stage2_qres64_bc40_seed20260726 \
SAMPLE_NAME=step16c_stage2_qres64_bc40_seed20260726_val_ddim100_g1p0 \
SEED=20260726 DEVICE=cuda SAMPLE_BATCH_SIZE=1 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_sample_val.sh

RUN_NAME=step16c_stage2_qres64_bc40_seed20260726 \
SAMPLE_NAME=step16c_stage2_qres64_bc40_seed20260726_val_ddim100_g1p0 \
AUDIT_NAME=step16c_stage2_qres64_bc40_seed20260726_val_gate \
SEED=20260726 DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_audit_val.sh
```

只有两边 `STAGE2_AUDIT_STATUS.txt` 均为
`NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW` 时，才运行自动对照：

```bash
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_compare_capacity_ablation.sh
```

输出：

```text
code/ultra/16c_multiscale_latent_diffusion/evaluation/step16c_stage2_capacity_bc24_vs_bc40_seed20260726/
  STAGE2_CAPACITY_ABLATION.json
  STAGE2_CAPACITY_ABLATION.md
  capacity_ablation_metrics.csv
  training_curve_comparison.png
  capacity_sagittal.png
  capacity_coronal.png
  capacity_axial.png
```

比较脚本会强制确认除通道数和相应实现哈希外的训练合同完全一致，并确认validation病例、采样seed、
DDIM/CFG/精度及输入证据链一致。随机生成结果不是对真实病例的配对预测，因此禁止用paired
MAE/PSNR/SSIM宣布容量胜负。最终必须逐病例复核三视图；该结果标记为单seed探索性消融，
不会自动宣布winner，也不能解锁test或Step18。
