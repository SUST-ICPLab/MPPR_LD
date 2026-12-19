# Step14C–Step14D 高分辨率 Autoencoder Ablation 中文交接记录

更新时间：2026-08-02（Step19E oracle High64 PASS，但 generated-low32 全链 support 门禁 FAIL；Step19F train-only OOF 增益校准待运行）

> 当前一句话状态：Step14D、Step16C/16D、Step18 和 Step20 已闭合，冻结生产质量地板仍为 Step16C Stage2。
> Step19E 已解决 Step19C 的随机 High64 噪声：oracle 与 generated-low32 全链均能恢复连续细节，20/20 样本梯度更接近 real-AE。
> 但 generated-low32 全链 marginal support Dice 0.670662 -> 0.659540，下降 0.011122，略超预注册 0.01 容差，
> 因此正式全链 gate 为 FAIL，不能晋级。下一步仅运行 Step19F：使用56例 train-only cross-fit OOF 在固定
> 0.70/0.80/0.90/1.00 中选择一个全局 High64 增益；选择过程不读取 validation/test，也不修改 Step19E 权重。

## A0. 2026-07-31 Step19C 当前交接总览（新对话优先从这里开始）

### A0.1 目标与冻结边界

目标仍是以新生儿 BONBID HIE 为样本，提高条件生成 MRI 的清晰度、内部解剖一致性和病灶条件响应。固定 split 为 `56 train + 10 validation + 16 test`。Step19C 研发、cross-fit 和模型选择只允许使用 56 例 train；10 例 validation 只用于预注册 gate。Step19B 已访问过的 16 例 test 不得再次用于调参、选 checkpoint、选 seed、选图或决定是否继续。新的泛化结论必须使用新的 external holdout。服务器每次只运行一条命令，每个结果同步验收后才授权下一条。

### A0.2 Step19B 与 Step19C 当前结论

Step19 外部解剖预训练及 scratch/transfer 对照已完成，Step19B baseline 已冻结。高质量旧图中的 `original / scratch reconstruction / transfer reconstruction / abs error` 是 Autoencoder 配对重建，不是随机生成，不能作为生成质量已恢复的证据。Step19B 一次性 test 数值通过，但生成纹理仍较粗糙，因此改进转入 Step19C，禁止用已访问 test 回调 Step19B。

Step19C 模块为 `code/ultra/19c_three_scale_anatomy_generation/`。冻结分解为 `low16=D4(z64)`、`mid32=D2(z64)-U2(low16)`、`low32=U2(low16)+mid32`、`high64=z64-U2(low32)`。数据集审计已通过，SHA256：

```text
2D22C9F35018FA27C10AB2EA46DBD7E75DEB9C59ECFCF2A524AAA95AD78DAF62
```

Mid32 正式 seed `20260734` 的 best epoch/mixed validation/checkpoint 为 `340 / 0.3134085264 / 351D45EC802FD77B33681E024D15A34430C6EE01E4AA1F64DBCEB5C1128D26B8`；seed `20260735` 为 `310 / 0.3176860373 / 2E1EF06885D5B7C78BBD6E61A8D095BD70947FA7AEC1C4589D0C37D35797221C`。

seed `20260734` numeric gate 通过，但人工视觉 gate 已记录为 `FAIL`，`next_authorized_stage=investigate_mid32_visual_failure`。不得通过采样 seed `20260735` 规避失败，也不得把 low32 中间图称为最终 MRI。诊断显示 Mid32 相比 low16 的支持结构指标改善，主要视觉缺口是尚缺 high64 高频层。

High64 smoke 已通过：train loss `1.071335`，val loss `1.138768`，Q2 max abs `9.09e-12`，checkpoint `F00D82B623FA3FA90AB9338D3F1E67B9614F118C4E66DB7D41AC86499560B5F4`，`test_used=false`。这只证明实现可运行；正式训练必须等待 generated-low32 OOF 独立审计 PASS。

### A0.3 Mid32 五折 cross-fit 当前进度

冻结合同：fold 数量 `11,11,11,11,12`；每 fold `4620` optimizer updates；训练 seeds `20260750..20260754`；采样 seeds `20261001..20261005`；batch size 1；gradient accumulation 4；base channels 40。只能使用 `run_mid32_crossfit_fold_safe.sh`；原 wrapper 缺少 `limit_train_batches=0`，禁止使用。新 fold 必须 `RESUME=0`。

| fold | 状态 | fit/heldout | updates / epochs | final/latest SHA256 |
|---:|---|---:|---:|---|
| 0 | PASS | 45/11 | 4620 / 385 | `EAED5AB05AE9EA528B0C476D4BCE1B3D69694BE5704FC69A57426358EE450CC8` |
| 1 | PASS | 45/11 | 4620 / 385 | `2B161D241ED436DACDE28C88FC6644530063A0FE51576F9A4C272FEF4BC4FC68` |
| 2 | PASS | 45/11 | 4620 / 385 | `CA866B321B2900B79C37AFCC8F1612793D3BAA1C5FB47442C4FAD9FB47530521` |
| 3 | PASS | 45/11 | 4620 / 385 | `1134407249C9E1CF74DE4B5892077FACEA9510A23E3FF49545A9594AA52C30D3` |
| 4 | PASS | 44/12 | 4620 / 420 | `979F2577E84F68D8624E2996C8272BCFF70D36B0EA0EE7DD3F3178E2EB049A47` |

Fold1/2/3 历史均为 385 条，首末 loss 分别为 `1.154582 -> 0.324840`、`1.134986 -> 0.356076`、`1.137906 -> 0.323667`。Fold4 因 fit 数量为44、每完整 epoch 11次更新，历史为420条，loss `1.117906 -> 0.341803`。五折均无 NaN/Inf；heldout 未参与训练或选模，official validation/test 未使用，`final.pt` 与 `latest.pt` 哈希一致。五折 heldout 数量为 `11,11,11,11,12`，合计56且唯一 subject 也是56，fit/heldout 交集均为0。EMA 动态严格重载由 OOF exporter 强制执行。

### A0.4 当前唯一命令与后续顺序

```bash
DECISION=PASS \
REVIEWER=YOUR_REVIEWER_ID \
NOTE='OOF-low32 intermediate gate passed without systematic collapse; high64 is not yet included.' \
bash code/ultra/19c_three_scale_anatomy_generation/run_record_mid32_oof_visual_gate.sh
```

Mid32 OOF payload 共56例，SHA256 为 `438E416F02290AFC52BE306AA721938BF14855CEE72CABACB816809CB18B4CD6`。独立 audit 状态为 `NUMERIC_PASS_REQUIRES_MID32_OOF_VISUAL_REVIEW`，`flags=[]`；五折 manifold fraction 均为1.0，条件响应中位数13.3913，96.43%病例响应比大于1，generated-low32梯度中位数0.02277，support Dice中位数0.69493。三视图显示 OOF-low32 仍明显平滑，但未见系统性结构塌缩；这是 intermediate conditioning gate，不是最终 MRI 清晰度 gate。记录 visual gate 后才可实现和训练 High64。

## A. 2026-07-24 当前交接总览（新对话从这里开始）

### A.1 课题最终目标

本课题的最终目标不是只得到“看起来像”的生成图，而是建立一条可审计、可复现、无数据泄漏的早产儿三维脑MRI正常/病灶双状态生成与下游验证链：

1. 用高分辨率 Autoencoder 保留真实图像的脑轮廓、内部解剖、病灶边界和高频纹理；
2. 用条件生成模型学习全局结构与高频 residual，并通过显式`lesion_state`同时支持无病灶和有病灶生成；病灶分支进一步控制位置、范围、数量或严重度，同时保持解剖条件响应、样本多样性和 latent manifold 合理；
3. 通过固定 real-only validation/test 和多 seed Step18 实验，检验合成训练数据是否真实提高下游分割，而不是只提高视觉观感；
4. 对 split、normalization、checkpoint、代码版本、人工 gate 和一次性 test 全程绑定 SHA256，避免 subject leakage、validation 反复调参和 test 污染；
5. 最终形成可用于论文的消融、生成质量、下游有效性、统计不确定性和失败分析证据。

最终科学主张必须同时满足：

```text
reconstruction fidelity PASS
conditional generation quality PASS
normal and lesion-present generation both validated
lesion state is disentangled from modality/domain/age
two-seed reproducibility PASS
one-time final test PASS
downstream utility evaluated with fixed real test
all test_used / leakage contracts auditable
```

### A.2 当前冻结数据边界

```text
total subjects = 82
train          = 56
validation     = 10
test           = 16
```

固定 split 不得改变。当前允许使用范围：

| 数据 | 当前用途 | 是否允许 |
|---|---|---:|
| 56 train | Stage 1/2训练、五折 OOF、容量探针 | 是 |
| 10 validation | 已预注册 checkpoint selection 与正式生成 gate | seed20260726已按协议使用；seed20260727可按同一协议使用 |
| 16 test | 最终一次性评估 | 否，继续锁定 |

任何容量选择只能看 train-only CUDA 可行性，不能看 validation loss 或图像质量；任何正式超参数改变必须在两个 Stage 2 seed 开始前统一完成。

### A.3 已经完成且不得无故返工的阶段

| 阶段 | 结论 | 当前解释 |
|---|---|---|
| Step14D `highres_c2_s64` Autoencoder | PASS、冻结 | validation、一次性 final test、decoder robustness 均完成；这是当前生成链唯一允许使用的 decoder |
| Step14D re-encoded `2x64^3` latent | PASS、冻结 | 完整82例，train-only normalization 与 split 已绑定 |
| Step16B旧 latent diffusion | FAIL、封存 | 低频联合分布、脑形和内部解剖失败；禁止复用权重、样本或 sampler 结论 |
| Step16C Phase A dataset/support/scale | PASS、冻结 | 新 anatomical support 语义、精确 `D/U/Q` 分解和双人工 gate 已完成 |
| Step16C Stage 1 seed `20260724` | PASS | 固定 validation numeric、decoder/support、三视图人工 gate 通过 |
| Step16C Stage 1 seed `20260725` | PASS | 独立重复通过；双种子 promotion 已冻结 |
| Stage 1 五折 cross-fitting | 5/5 PASS | seeds `20260740..20260744`，56例 train 每例严格 OOF一次 |
| 56例 OOF low | PASS | numeric、manifold、condition、decoder support 与人工三视图通过 |
| Stage 2代码实现 | PASS（实现层面） | Q-residual训练、采样、audit、人工 gate、双种子 promotion 已实现 |
| Stage 2基础 smoke | PASS | 两批前后向、完整固定 validation、checkpoint、RNG和证据链通过；不代表生成质量 |
| Stage 2 `base40` train-only容量探针 | PASS、冻结 | 12.004M参数，peak reserved 1.092 GiB，Q误差最大5.51e-7，未访问validation/test |
| 并行启动的Stage 2 `base24` seed20260726 | 训练PASS、归档消融 | 旧正式合同下400/400 epoch完整；因base40已在查看其曲线前冻结，不进入base40双seed promotion |
| Stage 2 `base40` seed20260726 | 完整gate PASS | 400/400 epoch；mixed score 0.285278；21/21 numeric与正式三视图visual PASS；test未使用 |
| base24 vs base40容量消融 | PASS、探索性归档 | 同seed/同噪声/同validation；base40 score约改善8.75%，结构指标小幅改善且无新增系统性伪影 |

Step14D 和 Stage 1/OOF 不需要因 Stage 2 通道数调整而重训。它们是冻结输入，不依赖 Stage 2 U-Net 容量。

### A.4 已确认的关键科研结论

1. `64^3` spatial latent 相比旧 `32^3` latent 显著改善重建边缘、高频细节和病灶边界；主要平滑瓶颈确实与 latent 空间分辨率有关。
2. 最终 Autoencoder 为 `highres_c2_s64`，不是失败的 Step16B；Step14D decoder 已被独立验证并冻结。
3. 单个直接生成 `2x64^3` latent 的 Step16B 失败，不代表 Autoencoder 失败。失败源于生成模型未学好全局低频空间联合分布及旧条件语义不足。
4. Step16C 将生成拆成 Stage 1 low16 与 Stage 2 Q-residual：Stage 1负责全局结构，Stage 2只能补充高频，代数上不能改写 low。
5. Stage 1 已通过两个独立 seed 和56例泄漏隔离 OOF 验证；Stage 2首个base40 seed也已完整PASS。当前未解决的主线问题已转为第二seed复现性、一次性test泛化、正式合成训练集QC及Step18下游效用。

### A.5 当前 Stage 2 科学合同

```text
D = avg_pool3d(kernel=4,stride=4)
U = nearest repeat-interleave factor=4
Q = I - UD

low      : 2x16x16x16
residual : 2x64x64x64
parent   = U(low) + residual
D(residual) = 0
D(parent)   = low
```

训练和采样必须把 residual target、Gaussian noise、v prediction、DDIM clean/noise estimate 和每个采样步投影到 `Q`。投影噪声使用 `sqrt(64/63)` 边际方差修正。训练 low 条件固定为期望比例：

```text
50% true low
50% leakage-free OOF generated low
```

OOF low 是同条件随机生成，不是真实病例的配对预测；禁止据此报告 paired MAE、PSNR 或 SSIM。正式 checkpoint selection 固定为：

```text
0.5 * true-low oracle fixed projected v-MSE
+ 0.5 * two independent Stage1-seed generated-low fixed projected v-MSE
```

正式采样固定为 projected DDIM100、CFG1.0、FP32。正式训练 seeds 固定为 `20260726`、`20260727`，两者必须使用完全相同的模型、batch、accumulation、epoch、optimizer、validation 和 sampler 合同。

### A.6 当前唯一进行中的事项

`base_channels=40` 容量探针已经通过，正式 Python validator、训练脚本和教程现统一冻结为：

```text
base_channels             = 40
trainable parameters      = 12,003,834
physical batch            = 1
gradient accumulation     = 4
effective batch           = 4
epochs                    = 400
formal seeds              = 20260726,20260727
```

第一个base40正式seed `20260726` 已完成全部gate。当前唯一允许的服务器训练是第二个独立重复
`20260727`。不得改变任何模型、batch、epoch、optimizer、validation或sampler参数，也不得访问test。

```bash
cd ~/Projects/Generation\ Learning
conda activate infants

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

### A.7 容量探针结果与最终决定

正式结果文件：

```text
code/ultra/16c_multiscale_latent_diffusion/audit/stage2_capacity/base40_bs1.json
SHA256 = 69C6D980717593ADE0863DAE0421332963205E62BEC8A60013E487BFF4AF4BA5
```

逐项结果：

```text
status                         = CAPACITY_PROBE_PASS_NO_VALIDATION_OR_TEST_USED
parameters                     = 12,003,834
optimizer state elements       = 24,007,850
loss / gradient norm           = 1.0686131 / 2.0799119（均finite）
peak allocated / reserved      = 0.781696 / 1.091797 GiB
GPU total / free after step    = 21.482849 / 19.151855 GiB
maximum Q error                = 5.51343e-7
official validation used       = false
test used                      = false
runtime                        = Python 3.9.25, PyTorch 2.7.1+cu118
GPU                            = NVIDIA GeForce RTX 2080 Ti
```

它满足此前在看结果前冻结的全部规则：状态正确、AdamW状态真实分配、数值finite、最大Q误差小于 `1e-5`、peak reserved远小于17 GiB、validation/test均未使用。因此按照原决策规则，**Stage 2最终容量固定为 `base_channels=40`**。

虽然显存还可容纳更大网络，但不得继续按空闲显存追到48/64：容量探针只证明“能运行”，不证明“泛化更好”；56个训练病例下更大模型增加过拟合风险，而且继续扩容会违反预先写明的“base40通过即采用40”规则。单步loss也禁止用于容量质量比较。

### A.8 后续完整执行路线

#### 阶段1：冻结最终 Stage 2容量（已完成）

1. `base40_bs1.json` 已检查并满足所有规则；
2. 最终选择40，无需base32 fallback；
3. 已同步修改 `verify_formal_training_protocol`、`run_stage2_train.sh`、教程和本交接文档；
4. 修改后代码完成Python 3.9 parse/compile、Bash `-n` 和哈希归档；
5. 两个正式seed此后禁止再改变容量。

#### 阶段2：正式 Stage 2 seed `20260726`

1. 以冻结合同训练400 epoch，physical batch 1、effective batch 4；
2. 只使用预注册 mixed validation denoising score选 `best.pt`；
3. 检查训练趋势、best/latest、resume状态、EMA、NaN/Inf和test隔离；
4. 运行固定 validation sampling：每例2个 true-low oracle、4个 generated-low端到端样本和1个 lesion-null counterfactual；
5. 运行独立 numeric audit；
6. 只有状态为 `NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW` 才进行10例三视图人工复核；
7. 人工确认无空脑、断裂、脑外大块伪影、棋盘格、结构塌缩，且 residual 真正恢复合理边缘/纹理后，才记录该 seed 的正式 gate。

#### 阶段3：独立重复 seed `20260727`

完全复用阶段2合同，禁止根据第一个 seed 的图像改变模型或 sampler。第二个 seed 必须独立完成训练、固定采样、numeric audit和人工三视图 gate。

#### 阶段4：Stage 2双种子 promotion

仅当两个 seed 都正式 PASS，运行 `run_stage2_promote_two_seeds.sh`。在两个已人工 PASS候选中，按预注册 mixed validation score选择较低者。promotion 仍必须保持：

```text
test_access_authorized = false
test_used              = false
```

#### 阶段5：注册一次性 final test协议

在查看16例 test前冻结：最终 checkpoint、DDIM/CFG/precision、sample seeds、样本数、所有 numeric阈值、三视图规则、失败处理和“test后禁止回调validation”的边界。单独生成不可变 protocol JSON 后，才允许一次性解锁 test。

#### 阶段6：一次性 Stage 2 final test

对16例 test运行一次固定端到端生成与独立审计。test只能给出最终估计，不能用于再次选择 checkpoint、通道数、采样步数或 guidance。若失败，应如实报告外部泛化失败，不允许回到validation继续调参后重测同一test。

#### 阶段7：生成正式训练增强数据

只有 final test通过后，才可用晋级模型生成 Step18训练增强数据。生成源和条件必须严格来自56例train边界；validation/test保持100%真实且不得进入生成模型训练或增强源。需要导出manifest、subject provenance、随机seed、checkpoint和代码哈希，并做图像/标签一致性与近复制审计。

#### 阶段8：重新运行 Step18 downstream validation

使用固定56/10/16 split和相同分割网络训练预算，比较至少：

```text
real_only
traditional augmentation
copy_paste
new Step16C generative augmentation
```

所有组使用相同训练/validation/test病例、epoch、early stopping和多个独立seed。主要结论应基于真实16例test上的病例级Dice及预注册统计；合成数据绝不能进入val/test。旧 Step18结果可作为历史基线，但不能替代新生成模型的公平重跑。

#### 阶段9：统计分析与论文整理

汇总 reconstruction、latent manifold、condition response、diversity、decoder support、visual gate、downstream Dice和失败案例。报告病例级分布、均值/中位数、95% CI、配对比较、seed稳定性、阈值来源和全部负结果；明确区分 Autoencoder PASS、Step16B FAIL、Stage1 PASS、Stage2结果和Step18下游效果。

### A.9 当前主要瓶颈和风险

| 风险 | 当前状态 | 控制方法 |
|---|---|---|
| Stage 2容量过小 | 已关闭 | base40探针PASS并冻结；12.004M参数，peak reserved 1.092 GiB |
| 56例数据下过拟合 | 持续风险 | 不追求填满显存；EMA、dropout、两个seed、固定validation |
| generated-low分布偏移 | 已显式处理 | 50% true low + 50% leakage-free OOF low |
| residual破坏全局结构 | 代数控制 | 所有对象和采样步强制Q投影，检查 `D(residual)` |
| 条件无响应 | Stage1 PASS；Stage2 seed20260726 PASS | 第二seed重复lesion-null、support和shifted-condition audit |
| 视觉好但下游无效 | 尚未回答 | 最终必须完成固定真实test上的Step18多seed比较 |
| validation/test泄漏 | 当前为0 | 哈希证据链、一次性test protocol、test锁 |
| 单seed偶然性 | Stage1已解决；Stage2完成1/2 | seed20260727独立gate及双seed promotion |

### A.10 当前禁止事项

- 禁止重新启用或微调 Step16B diffusion 权重；
- 禁止因 Stage 2容量调整而重训已冻结 Step14D或Stage1；
- 禁止容量探针访问10例validation或16例test；
- 禁止只修改一个正式seed的模型、batch、epoch或sampler；
- 禁止把随机生成样本与真实病例解释为paired reconstruction；
- 禁止numeric gate失败时凭视觉写PASS；
- 禁止两个Stage2 seed和promotion完成前访问test；
- 禁止Stage2 final test完成前将样本用于新Step18正式实验；
- 禁止从test结果返回调参并再次报告同一test为无偏结果。

### A.11 新对话交接时必须先看的文件

```text
本交接总文档：
code/ultra/14c_high_resolution_autoencoder/STEP14C_HANDOFF_ZH.md

Stage 2运行教程：
code/ultra/16c_multiscale_latent_diffusion/STAGE2_README_ZH.md

当前Stage2核心代码：
code/ultra/16c_multiscale_latent_diffusion/scripts/stage2_common.py
code/ultra/16c_multiscale_latent_diffusion/scripts/train_stage2_residual.py
code/ultra/16c_multiscale_latent_diffusion/scripts/sample_stage2_validation.py
code/ultra/16c_multiscale_latent_diffusion/scripts/audit_stage2_validation.py

已通过的容量探针与结果：
code/ultra/16c_multiscale_latent_diffusion/scripts/probe_stage2_capacity.py
code/ultra/16c_multiscale_latent_diffusion/run_stage2_capacity_probe.sh
code/ultra/16c_multiscale_latent_diffusion/audit/stage2_capacity/base40_bs1.json

最近已通过的基础smoke：
code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage2_qres64_smoke

已归档的旧base24完整训练（不得混入base40 promotion）：
code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage2_qres64_seed20260726
```

后续每获得一个新结果，必须先检查文件内容、哈希、数值和图像，再更新本节“当前唯一进行中的事项”和文末按时间排列的实验记录；不能只记录“已完成”。

## 0. 关键研究里程碑（后续交接必须保留）

### 2026-07-22：64³ spatial latent 明显解决主要边缘平滑问题

这是当前课题的重要正向结果，不应被后续单项严格 gate 的 `FAIL` 字样误解为“模型整体
失败”。固定10例 validation 的第三组 montage（`highres_c1_s64`）在视觉上明显优于
`c1-s32` 和 `c4-s32`：

- 脑外缘更清晰并更接近真实轮廓；
- 脑室、深部灰质和局部组织边界保留更完整；
- 高频纹理显著恢复，旧模型的大面积平滑减轻；
- absolute-error 图中的脑内结构误差明显减少；
- 当前展示切片未见明显振铃、棋盘格或系统性过锐化。

定量结果与视觉观察一致。相比此前最强的 Step14C `c4-s32`，`c1-s64` 在固定 validation
上取得：

| 指标 | 提升 |
|---|---:|
| MAE | 37.69% |
| RMSE | 42.94% |
| SSIM | 7.14% |
| gradient MAE | 32.55% |
| high-frequency MAE | 25.30% |
| gradient energy ratio error | 59.23% |
| lesion MAE | 49.30% |
| lesion-boundary MAE | 48.19% |

以上8项均在10/10 validation 病例上改善。这提供了直接证据：把 latent spatial resolution
从 `32³` 提升到 `64³`，是目前解决重建边缘平滑、病灶边界丢失和高频细节不足最有效的
改动之一。该结果进一步加强了 Step14C 已得到的因果链：主要瓶颈是 latent 的空间采样
分辨率，而不只是 latent 标量总数或通道容量。

当前没有直接进入 final test 的唯一原因，是预先定义的严格 lesion-contrast non-worse gate：

~~~text
c4-s32 lesion contrast ratio error = 0.072012
c1-s64 lesion contrast ratio error = 0.073711
absolute difference                = 0.001700
relative change                    = -2.36%
paired 95% CI                      = [-0.053023, 0.047091]
~~~

该置信区间跨0，没有统计证据证明 lesion contrast 真实退化；但为了不在看到 validation 后
事后放宽规则，仍将其诚实记录为边界性 overall FAIL。科学解释应同时保留两部分：

1. **工程与重建结论：c1-s64 是当前边缘和整体重建质量最好的候选，提升显著；**
2. **模型晋级结论：由于一个预设严格 gate 边界性失败，尚未获准进入 final test。**

因此下一步不是放弃64³ latent，也不是退回32³，而是运行预先定义的 `c2-s64` fallback，
检验增加第二个 latent channel 能否保留上述巨大边缘收益，同时改善或稳定 lesion contrast。
无论 c2 结果如何，`c1-s64` 结果都应作为论文/研究记录中的重要消融证据长期保留。

## 1. 当前研究背景

目前观察到生成图像存在边缘平滑、高频细节不足和病灶边界不够清晰的问题。旧 autoencoder 的 latent contract 是：

~~~
输入：1 × 128 × 128 × 128
latent：8 × 16 × 16 × 16
输出：1 × 128 × 128 × 128
~~~

每个 latent 空间位置大约对应输入体数据中 8×8×8 的区域，因此脑组织边界、病灶边缘和局部高频结构可能在编码阶段被过度压缩。

Step14C 的目标是验证：提高 latent 空间分辨率，是否能够改善 autoencoder reconstruction 的边界和高频信息保存。

## 2. Step18 当前状态

Step18 固定病例划分已经确认：

~~~
train：56
val：10
test：16
total：82
~~~

固定 split 文件：

~~~
code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv
~~~

Step18 旧 downstream validation 已经完成过训练和输出检查。Step14C 不会覆盖旧 Step14B、Step16 或旧 Step18 结果。

## 3. Step14C 已完成内容

新代码目录：

~~~
code/ultra/14c_high_resolution_autoencoder/
~~~

主要文件：

~~~
scripts/train_highres_autoencoder.py
scripts/evaluate_highres_autoencoder.py
scripts/summarize_14c_ablation.py
scripts/export_highres_latents.py

run_train_highres_autoencoder.sh
run_train_highres_autoencoder.ps1
run_evaluate_highres_autoencoder.sh
run_evaluate_highres_autoencoder.ps1
run_summarize_14c_ablation.sh
run_summarize_14c_ablation.ps1
run_export_highres_latents.sh
run_export_highres_latents.ps1
run_14c_ablation.sh
run_14c_ablation.ps1
README.md
STEP14C_HANDOFF_ZH.md
~~~

## 4. 实验组设计

### 4.1 lowres_control

~~~
1 × 128³ → 8 × 16³ → 1 × 128³
~~~

这是当前旧 latent contract 的控制组。

### 4.2 highres_c1_capacity_matched

~~~
1 × 128³ → 1 × 32³ → 1 × 128³
~~~

latent 标量数量为：

~~~
1 × 32³ = 32,768
8 × 16³ = 32,768
~~~

该组用于区分“空间分辨率提高”与“latent 总容量增加”。

### 4.3 highres_c4_s32

~~~
1 × 128³ → 4 × 32³ → 1 × 128³
~~~

这是实际的高分辨率工程候选，latent 标量数量是 control 的 4 倍。

注意：highres_c4_s32 同时改变了空间分辨率和 latent 总容量，因此它是工程候选 ablation，不是完全纯粹的空间分辨率因果证明。需要更强因果解释时，应同时运行 highres_c1_capacity_matched。

## 5. 固定训练条件

各实验组固定：

- Step18 subject split；
- 输入尺寸 128³；
- 中心 crop/pad 规则；
- percentile normalization；
- loss 项及权重；
- optimizer 和 learning rate；
- batch size；
- random seed；
- early stopping；
- deterministic posterior mean mu reconstruction；
- test subjects。

训练 loss：

~~~
weighted L1
+ gradient L1
+ high-frequency L1
+ lesion-boundary L1
+ lesion-local-shell contrast L1
+ small KL regularization
~~~

checkpoint 只根据 validation composite loss 选择。test split 只用于最终评估，不用于 early stopping 或调参。

## 6. 当前实际完成状态

### 已完成

- Step14C 独立目录和代码已经建立；
- control、capacity-matched、high-resolution candidate 均已支持；
- 固定 Step18 split 数量检查已经加入代码；
- 训练、评估、paired summary、latent export 已完成；
- evaluation 使用 deterministic mu reconstruction；
- 支持 MAE、RMSE、局部 3D SSIM、gradient MAE、high-frequency MAE；
- 支持 lesion MAE、lesion boundary MAE、lesion contrast preservation；
- 支持 reconstruction NIfTI 和 montage；
- paired bootstrap confidence interval 已加入 summary；
- latent export 默认要求 ablation gate 通过；
- latent normalization 只使用 train subjects 计算；
- 4 个 Python 文件通过 py_compile；
- 5 个 PowerShell wrapper 通过 parser；
- paired summary 已通过模拟病例 gate smoke test。

### 尚未完成

Step14C 正式 GPU 训练尚未在服务器上运行。需要在 Linux infants conda 环境中完成正式训练、评估和 gate。

当前 Windows 桌面环境没有项目训练 Python/PyTorch、Bash 或 WSL，因此没有在本地启动 GPU 训练。这不是训练失败，而是本地环境不具备训练依赖。

## 7. 正式运行顺序

### 第 1 步：进入服务器环境

~~~bash
conda activate infants
cd ~/Projects/Generation\ Learning
~~~

### 第 2 步：确认 split

~~~bash
python -c "import csv,collections; p='code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv'; c=collections.Counter(r['split'] for r in csv.DictReader(open(p))); print(c)"
~~~

必须得到 56 train、10 val、16 test。

### 第 3 步：检查 shell

~~~bash
bash -n code/ultra/14c_high_resolution_autoencoder/*.sh
~~~

### 第 4 步：可选 smoke test

~~~bash
RUN_NAME=step14c_smoke_lowres \
SPATIAL_DOWNSAMPLE=8 \
LATENT_CHANNELS=8 \
EPOCHS=1 PATIENCE=1 BATCH_SIZE=1 BASE_CHANNELS=8 \
SEED=20260721 DEVICE=cuda OVERWRITE=1 \
bash code/ultra/14c_high_resolution_autoencoder/run_train_highres_autoencoder.sh
~~~

评估 smoke checkpoint：

~~~bash
CHECKPOINT=code/ultra/14c_high_resolution_autoencoder/outputs/step14c_smoke_lowres/best.pt \
RUN_NAME=step14c_smoke_lowres_test \
DEVICE=cuda OVERWRITE=1 \
bash code/ultra/14c_high_resolution_autoencoder/run_evaluate_highres_autoencoder.sh
~~~

### 第 5 步：正式主实验

~~~bash
ARMS=lowres_control,highres_c4_s32 \
EPOCHS=100 PATIENCE=20 BATCH_SIZE=1 BASE_CHANNELS=24 \
SEED=20260721 DEVICE=cuda RESUME=1 \
bash code/ultra/14c_high_resolution_autoencoder/run_14c_ablation.sh
~~~

该命令自动完成 control 训练、candidate 训练、固定 test 评估、paired summary 和 gate。

### 第 6 步：可选容量匹配实验

~~~bash
ARMS=lowres_control,highres_c1_capacity_matched,highres_c4_s32 \
EPOCHS=100 PATIENCE=20 BATCH_SIZE=1 BASE_CHANNELS=24 \
SEED=20260721 DEVICE=cuda RESUME=1 \
bash code/ultra/14c_high_resolution_autoencoder/run_14c_ablation.sh
~~~

RESUME=1 会跳过已有 best.pt 和 evaluation CSV。需要重跑时使用 FORCE=1。

## 8. 输出位置

训练输出：

~~~
code/ultra/14c_high_resolution_autoencoder/outputs/<run_name>/
~~~

重点文件：

~~~
best.pt
best_lesion.pt
run_config.json
training_history.json
training_summary.json
~~~

评估输出：

~~~
code/ultra/14c_high_resolution_autoencoder/evaluation/<run_name>_test/
~~~

重点文件：

~~~
reconstruction_metrics.csv
evaluation_summary.json
evaluation_report.md
real_vs_reconstruction.png
reconstructions/*_reconstruction.nii.gz
~~~

paired ablation 输出：

~~~
evaluation/ablation_c4_vs_control/
evaluation/ablation_c1_vs_control/
~~~

重点文件：

~~~
ablation_summary.json
ablation_report.md
paired_case_differences.csv
GATE_PASS.txt
~~~

## 9. Gate 判定规则

只有满足以下条件，才允许把高分辨率 latent 交给 diffusion：

1. global MAE 相比 control 不恶化超过 5%；
2. gradient-energy ratio 更接近 1；
3. lesion boundary MAE 不变差；
4. lesion contrast preservation ratio 更接近 1；
5. 至少一个边缘相关指标严格改善；
6. 所有必需指标均存在。

梯度能量和 contrast ratio 的理想值是接近 1，而不是越大越好。过大的值可能意味着过锐化或伪影。

查看 gate：

~~~bash
cat code/ultra/14c_high_resolution_autoencoder/evaluation/ablation_c4_vs_control/GATE_PASS.txt
~~~

如果是 FAIL，不要导出 latent，也不要重新训练 diffusion。

## 10. Gate 通过后的 latent 导出

~~~bash
CHECKPOINT=code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c4_s32/best.pt \
GATE_SUMMARY=code/ultra/14c_high_resolution_autoencoder/evaluation/ablation_c4_vs_control/ablation_summary.json \
OUTPUT_DIR=code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c4_s32_reencoded_latents \
SPLITS=train,val,test DEVICE=cuda BATCH_SIZE=1 \
bash code/ultra/14c_high_resolution_autoencoder/run_export_highres_latents.sh
~~~

导出内容：

~~~
reencoded_latents.pt
reencoded_latent_metadata.csv
reencoded_latent_summary.json
~~~

normalization statistics 只从 train subjects 计算，避免 validation/test 信息泄漏。

## 11. 后续 diffusion 交接要求

如果 highres_c4_s32 通过 gate，后续 diffusion 必须使用：

~~~
新的 latent：4 × 32 × 32 × 32
旧的 latent：8 × 16 × 16 × 16
~~~

二者不能直接兼容。必须：

1. 用 Step14C checkpoint 重新编码 latent；
2. 重新计算 train-only latent normalization；
3. 修改 diffusion 输入通道和空间尺寸；
4. 从头重新训练 diffusion；
5. 重新执行 Step18 downstream validation；
6. 比较旧 pipeline 与新 pipeline。

禁止把 4×32³ latent 直接接到旧的 8×16³ diffusion checkpoint。

## 12. 科学限制

- highres_c4_s32 同时增加空间分辨率和 latent 总容量；
- highres_c1_capacity_matched 能加强空间分辨率解释，但仍会改变 encoder/decoder 结构；
- 当前只有 1 个 seed 和 16 个 test subjects，属于机制性验证，不足以单独形成强群体统计结论；
- 正式论文结论前，应使用多个 seed 重复 paired experiment；
- test 指标只能用于最终报告和 promotion gate，不应反复调参。

## 13. 交接任务清单

~~~
[?] 是否单独执行过 shell syntax check 未记录，但正式 wrapper 已成功运行
[?] 是否执行过独立 smoke test 未记录
[x] 训练 lowres_control + highres_c4_s32
[x] 检查两个 test reconstruction report 和 montage
[x] 检查 ablation_c4_vs_control/GATE_PASS.txt，结果为 PASS
[x] 运行 highres_c1_capacity_matched，gate 为 PASS，容量匹配结论成立
[ ] 只有 gate PASS 后导出 4×32³ latent
[ ] 重新设计并训练兼容的新 diffusion
[ ] 重新运行 Step18 downstream validation
~~~

## 14. 最终决策原则

~~~
先验证 autoencoder reconstruction
↓
验证高分辨率 latent 是否通过 paired gate
↓
通过后重新导出 latent
↓
重新训练 diffusion
↓
重新完成 Step18 downstream validation
~~~

在 Step14C gate 通过之前，不应把边缘平滑问题完全归因于 diffusion，也不应直接投入新的 diffusion 长时间训练。

## 15. 交接文件持续更新规则

从本记录建立开始，每次产生新的研究结果，都必须同步更新本文件，不能只在聊天记录中说明。

需要更新的事件包括：

- smoke test 完成或失败；
- 任一实验组开始、暂停、恢复或完成训练；
- best checkpoint、best epoch 或 early stopping 发生变化；
- test reconstruction evaluation 完成；
- paired ablation gate 得到 PASS 或 FAIL；
- reconstruction montage 或 NIfTI 人工检查得到新结论；
- high-resolution latent 导出完成；
- latent normalization statistics 生成；
- 新 diffusion 开始或完成训练；
- Step18 downstream validation 得到新结果；
- 发现数据泄漏、代码错误、配置变化或实验设计调整。

每次更新至少记录：

1. 更新时间；
2. 执行的完整命令或关键配置；
3. 输出目录和 checkpoint 路径；
4. 关键训练、验证和测试指标；
5. 是否通过当前阶段的科学判定；
6. 对研究结论的影响；
7. 下一步动作；
8. 尚未解决的问题。

维护原则：旧结果不删除；如结论发生变化，应保留原结论并标记为“已被后续结果修正”，以保证研究过程可以追溯。

## 16. 2026-07-21 Step14C 正式实验结果更新

### 16.1 运行完成情况

以下两个正式实验组已经完成 100 epochs 训练、固定 test split 评估和 paired ablation：

~~~
step14c_lowres_control
step14c_highres_c4_s32
~~~

实际共同配置：

~~~
train subjects：56
val subjects：10
test subjects：16
epochs：100
batch size：4
base channels：24
seed：20260721
learning rate：1e-4
gradient loss weight：1.0
high-frequency loss weight：0.75
lesion-boundary loss weight：0.15
lesion-contrast loss weight：0.5
KL weight：1e-5
decode source：deterministic mu
~~~

两组病例划分完全一致，未发现 subject split 不一致。

### 16.2 训练结果

| 实验组 | latent contract | 参数量 | best epoch | best val loss | best val lesion L1 |
|---|---|---:|---:|---:|---:|
| lowres_control | 8×16×16×16 | 4,954,529 | 85 | 0.187804 | 0.125952 |
| highres_c4_s32 | 4×32×32×32 | 1,216,953 | 96 | 0.105882 | 0.070560 |

说明：highres 的 best composite checkpoint 在 epoch 96；最低 validation lesion L1 出现在 epoch 97，对应 best_lesion.pt。正式 test evaluation 使用的是按 composite validation loss 选择的 best.pt，符合预先定义的 checkpoint 选择规则。

高分辨率组的 validation composite loss 相比 control 下降约 43.6%，最低 validation lesion L1 下降约 44.0%。高分辨率模型参数量反而更少，因此改善不是通过简单增加网络参数量得到的；但其 latent 标量总容量是 control 的 4 倍，仍需 capacity-matched 实验加强因果解释。

### 16.3 固定 test paired 结果

固定 16 个 test subjects 上，highres_c4_s32 相比 lowres_control：

| 指标 | control | highres | 改善 |
|---|---:|---:|---:|
| MAE | 0.063788 | 0.039926 | 37.41% |
| RMSE | 0.141761 | 0.092937 | 34.44% |
| local 3D SSIM | 0.804744 | 0.909073 | 12.96% |
| gradient MAE | 0.029037 | 0.024087 | 17.05% |
| high-frequency MAE | 0.022062 | 0.019497 | 11.62% |
| gradient-energy ratio error | 0.448933 | 0.267160 | 40.49% |
| lesion MAE | 0.165110 | 0.082521 | 50.02% |
| lesion boundary MAE | 0.189555 | 0.096943 | 48.86% |
| lesion contrast ratio error | 0.450707 | 0.134303 | 70.20% |
| non-lesion foreground MAE | 0.058398 | 0.036047 | 38.27% |

paired bootstrap 的主要 95% confidence interval 均支持 highres 改善：

~~~
MAE delta：[-0.028777, -0.019174]
lesion boundary MAE delta：[-0.113197, -0.073915]
gradient MAE delta：[-0.005421, -0.004482]
high-frequency MAE delta：[-0.002881, -0.002250]
SSIM delta：[0.093143, 0.117890]
~~~

病例一致性：

~~~
MAE：16/16 改善
RMSE：16/16 改善
gradient MAE：16/16 改善
high-frequency MAE：16/16 改善
lesion MAE：16/16 改善
lesion boundary MAE：16/16 改善
non-lesion foreground MAE：16/16 改善
gradient-energy ratio error：16/16 改善
lesion contrast ratio error：13/16 改善，3/16 变差
~~~

lesion contrast ratio error 变差的病例：

| subject | control error | highres error | delta |
|---|---:|---:|---:|
| 002 | 0.053655 | 0.126037 | +0.072382 |
| 306 | 0.014947 | 0.089172 | +0.074225 |
| 457 | 0.184094 | 0.278125 | +0.094032 |

尽管这 3 个病例的 contrast ratio error 轻度变差，highres 在全组的 contrast ratio error 仍下降 70.20%，并且 lesion contrast sign preservation 从 15/16 提高到 16/16。

### 16.4 Gate 结果

~~~
global_mae_noninferior_5_percent：PASS
gradient_energy_closer_to_one：PASS
lesion_boundary_error_not_worse：PASS
lesion_contrast_closer_to_one：PASS
at_least_one_edge_metric_strictly_better：PASS
all_required_metrics_available：PASS
overall_pass：PASS
~~~

Gate 文件：

~~~
code/ultra/14c_high_resolution_autoencoder/evaluation/ablation_c4_vs_control/GATE_PASS.txt
~~~

当前结果为 PASS。

### 16.5 可视化检查

已检查两个组的 real_vs_reconstruction montage：

- lowres control 存在明显内部纹理模糊、脑沟和病灶周围边界平滑；
- highres reconstruction 明显恢复更多内部组织结构和外部轮廓；
- 未观察到明显 checkerboard artifact；
- 未观察到明显全局过锐化；
- highres reconstruction gradient-energy ratio 为 0.733，control 为 0.551，理想值为 1.0；
- 因此边缘平滑问题得到显著缓解，但尚未完全消失；
- montage 的 error panel 使用病例内归一化，颜色亮度不能直接跨模型做定量比较，应以 paired CSV 指标为准。

可视化文件：

~~~
evaluation/step14c_lowres_control_test/real_vs_reconstruction.png
evaluation/step14c_highres_c4_s32_test/real_vs_reconstruction.png
~~~

每组 16 个 test reconstruction NIfTI 均已生成。

### 16.6 当前科学结论

工程结论：highres_c4_s32 明确优于 lowres_control，已经通过预先定义的 promotion gate，可以进入高分辨率 latent 导出和新 diffusion 设计阶段。

机制结论：当前结果强烈支持旧 16³ latent bottleneck 是边缘平滑的重要来源之一，但尚不能证明全部改善都由空间分辨率本身导致，因为 c4 组的 latent 总容量同时增加了 4 倍。

当前不能得出的结论：不能据此认为平滑问题已经完全解决，也不能认为 diffusion 不再贡献平滑。最终必须在重新训练兼容的 high-resolution diffusion 后，再比较生成图像质量。

### 16.7 下一步

优先顺序：

~~~
1. 单独检查病例 002、306、457 的 lesion contrast 和 reconstruction
2. 运行 highres_c1_capacity_matched，增强空间分辨率因果解释
3. highres_c4_s32 已通过 gate，可以导出 4×32³ mu latents
4. 使用 train-only statistics 重新建立 latent normalization
5. 设计兼容 4×32³ 输入的新 diffusion
6. 从头训练新 diffusion
7. 重新运行 Step18 downstream validation
~~~

禁止将新 4×32³ latent 直接接入旧 8×16³ diffusion checkpoint。

## 18. 2026-07-22 容量匹配组 c1 正式结果更新

### 18.1 运行状态

highres_c1_capacity_matched 已完成 100 epochs 训练、固定 16 个 test subjects 评估和 paired ablation。

实际配置：

~~~
latent contract：1 × 32 × 32 × 32
latent scalars：32,768
spatial downsample：4
base channels：24
parameter count：1,216,083
batch size：4
seed：20260721
epochs：100
best composite epoch：97
best validation loss：0.118287
best lesion epoch：100
best validation lesion L1：0.084658
~~~

c1 和 lowres control 的 latent 标量总数相同：

~~~
c1：1 × 32³ = 32,768
control：8 × 16³ = 32,768
~~~

因此 c1 对比 control 是当前最关键的容量匹配实验。

### 18.2 c1 对比 lowres control

| 指标 | control | c1 | 改善 |
|---|---:|---:|---:|
| MAE | 0.063788 | 0.043742 | 31.43% |
| RMSE | 0.141761 | 0.104639 | 26.19% |
| local 3D SSIM | 0.804744 | 0.886723 | 10.19% |
| gradient MAE | 0.029037 | 0.025740 | 11.35% |
| high-frequency MAE | 0.022062 | 0.020472 | 7.20% |
| gradient-energy ratio error | 0.448933 | 0.266556 | 40.62% |
| lesion MAE | 0.165110 | 0.102873 | 37.69% |
| lesion boundary MAE | 0.189555 | 0.116839 | 38.36% |
| lesion contrast ratio error | 0.450707 | 0.195980 | 56.52% |
| non-lesion foreground MAE | 0.058398 | 0.039145 | 32.97% |

病例一致性：

~~~
MAE：16/16 改善
RMSE：16/16 改善
SSIM：16/16 改善
gradient MAE：16/16 改善
high-frequency MAE：16/16 改善
gradient-energy ratio error：16/16 改善
lesion MAE：16/16 改善
lesion boundary MAE：16/16 改善
non-lesion foreground MAE：16/16 改善
lesion contrast ratio error：12/16 改善，4/16 变差
~~~

contrast ratio error 变差病例为 002、275、306、393，其中 275 的变差最大。需要在后续病例级检查中重点关注，但不改变总体 gate 结论。

### 18.3 c1 Gate

~~~
global_mae_noninferior_5_percent：PASS
gradient_energy_closer_to_one：PASS
lesion_boundary_error_not_worse：PASS
lesion_contrast_closer_to_one：PASS
at_least_one_edge_metric_strictly_better：PASS
all_required_metrics_available：PASS
overall_pass：PASS
~~~

Gate 文件：

~~~
code/ultra/14c_high_resolution_autoencoder/evaluation/ablation_c1_vs_control/GATE_PASS.txt
~~~

### 18.4 c1 对比 c4

| 指标 | c1 | c4 | 较优模型 |
|---|---:|---:|---|
| MAE | 0.043742 | 0.039926 | c4 |
| RMSE | 0.104639 | 0.092937 | c4 |
| SSIM | 0.886723 | 0.909073 | c4 |
| gradient MAE | 0.025740 | 0.024087 | c4 |
| high-frequency MAE | 0.020472 | 0.019497 | c4 |
| gradient-energy ratio error | 0.266556 | 0.267160 | c1，差异极小 |
| lesion MAE | 0.102873 | 0.082521 | c4 |
| lesion boundary MAE | 0.116839 | 0.096943 | c4 |
| lesion contrast ratio error | 0.195980 | 0.134303 | c4 |
| non-lesion foreground MAE | 0.039145 | 0.036047 | c4 |

c4 在 RMSE、SSIM、gradient MAE、high-frequency MAE、lesion MAE 和 lesion boundary MAE 上均为 16/16 病例优于 c1。c4 的 MAE 为 14/16 病例优于 c1。

c1 与 c4 的 gradient-energy ratio error 几乎相同，c1 为 0.266556，c4 为 0.267160。说明从 1 通道增加到 4 通道主要继续改善组织内容、病灶和边界重建，而没有进一步提高全局 gradient-energy ratio。

### 18.5 可视化结论

c1 montage 已检查：

- 相比 lowres control，c1 明显保留更多脑内结构和组织边缘；
- 在 latent 标量总数相同的条件下，32³ 空间 latent 明显优于 16³；
- 未观察到明显 checkerboard artifact；
- c1 仍存在一定平滑，说明 32³ latent 仍不是完全无损。

### 18.6 更新后的科学结论

容量匹配结果使结论明显增强：

在 latent 标量总数完全相同的情况下，仅把空间布局从 8×16³ 调整为 1×32³，就在 16/16 test subjects 的大多数关键指标上取得一致改善。因此，旧 16³ latent 的空间下采样确实是边缘平滑和细节丢失的重要原因，而不仅仅是总 bottleneck 容量不足。

额外容量仍然有价值：4×32³ 比 1×32³ 在病灶、边界、SSIM 和重建误差上进一步改善。因此当前工程上最优的已验证 autoencoder contract 仍是 4×32³。

### 18.7 当前决策

~~~
机制性对照：highres_c1_capacity_matched 已 PASS
工程候选：highres_c4_s32 已 PASS
当前推荐用于后续 diffusion：highres_c4_s32
下一项受控 ablation：保持输入 128³，测试 64³ spatial latent
不推荐：直接把输入插值到 256³
~~~

### 18.8 附图中的 Step18 状态说明

用户提供的终端截图显示：

~~~
Step18 group：step13
seed：20260720
训练在 epoch 77 early-stop
原因：validation 30 epochs 无改善
Step18 summary 和 evaluation 已完成
最终 checkpoint：best.pt
~~~

该截图属于 Step18 downstream validation 完成状态，不是 c1 autoencoder 训练日志。二者均已分别确认完成，不能把 Step18 Dice 与 Step14C reconstruction gate 混为同一指标。

## 19. 2026-07-22 Step14D 64³ spatial latent 实施更新

### 19.1 设计已经冻结

Step14D 当前阶段只改变 spatial latent resolution，不同时修改输入尺寸、decoder、loss 或 diffusion。

候选：

~~~
第一候选：1 × 64 × 64 × 64
第二候选：2 × 64 × 64 × 64，仅在 c1-s64 validation 容量不足时运行
输入输出：保持 1 × 128³
首选 physical batch：4
首选 gradient accumulation：1
effective batch：4
AMP：开启
~~~

固定工程基线为 Step14C 4×32³，机制基线为 Step14C 1×32³。

### 19.2 已完成代码

新目录：

~~~
code/ultra/14d_64_latent_autoencoder/
~~~

已实现：

- 实际 NIfTI fixed split、shape、统一 spacing、axis codes、affine、有限强度和 mask 一致性审计；
- spatial_downsample=2；
- c1-s64 和 c2-s64；
- gradient accumulation fallback（OOM 时使用，默认仍为 physical batch4）；
- validation-first paired comparison；
- validation gate 未通过时阻止 final test；
- final test gate；
- gate 通过后 latent export；
- train-only latent normalization；
- Linux Bash 和 Windows PowerShell 基础 wrapper；
- 中文逐步运行文档 README_ZH.md。

共享 Step14C model loader 已向后兼容地扩展为 spatial_downsample 2、4、8。既有 Step14C checkpoint contract 未改变。

### 19.3 严格运行顺序

~~~
1. run_preprocessing_audit.sh
2. 检查 preprocessing_audit_report.md
3. c1-s64 smoke training
4. run_14d_validation_ablation.sh
5. 检查两个 validation gate
6. 仅在 c1 容量不足时训练 c2-s64
7. 冻结候选
8. run_14d_final_test.sh
9. final test PASS 后 run_export_step14d_latents.sh
10. 从头训练兼容 64³ latent 的 diffusion
~~~

### 19.4 当前状态

代码已完成，尚未在服务器运行 Step14D preprocessing audit、smoke 或正式训练。

下一条应执行的命令：

~~~bash
bash code/ultra/14d_64_latent_autoencoder/run_preprocessing_audit.sh
~~~

详细的每一步命令见：

~~~
code/ultra/14d_64_latent_autoencoder/README_ZH.md
~~~

### 19.5 科学约束

- preprocessing audit 未通过时禁止训练 isotropic 64³ latent；
- c1-s64 validation 未完成前不运行 c2-s64；
- validation gate 未通过时禁止运行 final test；
- test 指标不用于返回调整 Step14D 模型；
- final test gate 未通过时禁止导出 latent；
## 20. 2026-07-22 Step14D preprocessing audit 结果

预处理审计已经在完整固定 split 上完成：

~~~
case count：82
train：56
val：10
test：16
~~~

实际 processed NIfTI contract：

| 检查项 | 结果 |
|---|---|
| actual shape | 82/82 = 128×128×128 |
| actual spacing | 82/82 = 1×1×1 |
| axis codes | 82/82 = RAS |
| image/mask shape match | 82/82 |
| image/mask affine match | 82/82 |
| non-finite flags | 0 |
| all flags | 空 |
| fixed split | True |
| isotropic_64_latent_allowed | True |

审计输出：

~~~
code/ultra/14d_64_latent_autoencoder/audit/preprocessing_contract/
  preprocessing_audit_report.md
  preprocessing_audit_summary.json
  preprocessing_case_audit.csv
~~~

结论：当前 processed array contract 满足 Step14D 的 1×64³ isotropic spatial latent 训练条件，可以继续 smoke training。

仍需保留的科学限制：processed 数据虽然是 1×1×1 spacing，但部分 original acquisition 的 z spacing 为 4–6 mm，因此 1 mm processed z 方向包含插值成分，不能解释为新增真实 through-plane 信息。ADC 物理单位 harmonization 也尚未完成。

下一条命令是 c1-s64 smoke：

~~~bash
ARM=highres_c1_s64 \
RUN_NAME=step14d_smoke_c1_s64 \
EPOCHS=1 PATIENCE=1 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 DEVICE=cuda \
OVERWRITE=1 \
bash code/ultra/14d_64_latent_autoencoder/run_train_step14d.sh
~~~

## 21. 2026-07-22 Step14D 服务器代码同步问题

服务器执行 Step14D smoke 时出现：

~~~
train_highres_autoencoder.py: error: argument --spatial-downsample: invalid choice: 2 (choose from 4, 8)
~~~

原因不是训练失败，而是服务器上的共享训练核心仍是旧版本。服务器上的
`run_train_step14d.sh` 已经存在，但它调用的
`code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py`
尚未同步最新 Step14D 修改，因此 parser 仍只允许 4、8，且不识别
`--gradient-accumulation-steps`。

处理规则：先同步最新共享训练核心，再重新运行 smoke；不要修改 Step14D wrapper
把 downsample 改回4，因为那会失去本次实验目标。



## 附录 A：2026-07-21 原始图像尺寸与 spacing 审计

已在服务器读取 data-new/BONBID_HIE/metadata.csv 的 original_shape 和 original_spacing。

代表性 original shape 包括：

~~~
128×128×16 至 128×128×64
160×160×18 至 160×160×25
256×256×23 至 256×256×60
160×144×20
另有已经标准化或接近各向同性的病例
~~~

最常见 spacing：

| 病例数 | spacing |
|---:|---|
| 24 | 2×2×2 |
| 20 | 1.375×1.375×6 |
| 14 | 0.8594×0.8594×2.2 |
| 3 | 1.562×1.562×4 |
| 3 | 0.8594×0.8594×4.5 |
| 2 | 0.7813×0.7813×2.2 |
| 2 | 1.375×1.375×4.8 |

其余病例还包含 2–6 mm 的 z spacing。metadata 中出现一条 1.375×6×1.375，需要后续确认是否为轴顺序或方向记录差异。

审计结论：

1. 原始数据的 in-plane matrix 和物理 spacing 高度异质；
2. 很多病例 z 方向层数少、层厚大，属于明显各向异性采集；
3. 直接把全部病例统一放大到 256³，不会产生新的真实 z 向结构，主要会增加插值体素和计算量；
4. 当前不建议立刻使用 256³ 输入或无空间压缩 latent；
5. 应继续保持标准化后的 128³ 输入，先测试更高空间分辨率的 64³ latent；
6. 在 Step14D 最终选择 64³ 各向同性或 64×64×32 各向异性 latent 前，需要确认预处理后的轴方向已经统一；
7. highres_c1_capacity_matched 已于 2026-07-22 完成并通过 gate，结果见第 18 节。

## 22. 2026-07-22 本地 Step14D 代码同步准备

已在本地完成 Step14D 服务器同步所需修改。服务器上传时必须同时覆盖以下共享核心文件：

~~~text
code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py
code/ultra/14c_high_resolution_autoencoder/scripts/evaluate_highres_autoencoder.py
code/ultra/14c_high_resolution_autoencoder/scripts/summarize_14c_ablation.py
code/ultra/14c_high_resolution_autoencoder/scripts/export_highres_latents.py
~~~

并同步整个目录：

~~~text
code/ultra/14d_64_latent_autoencoder/
~~~

本地静态检查已通过：上述 Python 文件及
`code/ultra/14d_64_latent_autoencoder/scripts/audit_preprocessing_contract.py`
均已完成 `py_compile`。由于本地环境没有 PyTorch，不能在 Windows 本地执行训练 parser；服务器同步后必须先运行：

~~~bash
cd ~/Projects/Generation\\ Learning
python code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py --help | grep -E "spatial-downsample|gradient-accumulation"
~~~

输出必须包含 `--spatial-downsample {2,4,8}` 和
`--gradient-accumulation-steps`。只有 parser 验证通过后，才允许重新运行
c1-s64 smoke；不要把 Step14D wrapper 的 downsample 改回 4。

## 23. 2026-07-22 Step14D c1-s64 smoke 结果

服务器已完成：

~~~text
code/ultra/14d_64_latent_autoencoder/outputs/step14d_smoke_c1_s64/
~~~

完整输出存在：

~~~text
best.pt
best_lesion.pt
run_config.json
training_history.json
training_summary.json
~~~

配置核对：

| 检查项 | 结果 |
|---|---:|
| input shape | 1×128×128×128 |
| spatial downsample | 2 |
| latent shape | 1×64×64×64 |
| base channels | 24 |
| physical batch size | 4 |
| gradient accumulation | 1 |
| effective batch size | 4 |
| device / AMP | CUDA / true |
| deterministic | true |
| split counts | 56 / 10 / 16 |
| parameter count | 282,003 |
| epochs completed | 1 |

第 1 epoch 指标：

| 指标 | train | val |
|---|---:|---:|
| total loss | 0.419706 | 0.245830 |
| global L1 | 0.255297 | 0.113135 |
| lesion L1 | 0.204877 | 0.214250 |
| gradient L1 | 0.039955 | 0.035338 |
| high-frequency L1 | 0.040415 | 0.033835 |
| lesion-boundary L1 | 0.219588 | 0.237671 |
| lesion-contrast L1 | 0.137574 | 0.054743 |

所有记录指标均为有限值，CUDA batch4 成功，checkpoint 正常生成。因此 smoke gate
判定为 **PASS**，可以进入正式 c1-s64 validation ablation。

科学限制：本次只有 1 epoch，train/val 数值仅用于确认数据流、反向传播、显存和
checkpoint contract 正常，不能据此判断 c1-s64 是否优于 Step14C c1-s32 或 c4-s32。
正式结论必须等待完整训练、固定 validation subjects 的逐病例配对比较和 gate 报告。

下一条命令：

~~~bash
ARM=highres_c1_s64 \
EPOCHS=100 PATIENCE=20 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 \
DEVICE=cuda RESUME=1 \
bash code/ultra/14d_64_latent_autoencoder/run_14d_validation_ablation.sh
~~~

注意：当前 wrapper 中的 `RESUME=1` 表示“若正式 run 的 checkpoint 已存在则跳过”，
不是从中断 epoch 继续优化。本次正式 run 名称为 `step14d_highres_c1_s64`，与 smoke
目录不同，所以首次运行不会被 smoke checkpoint 跳过；如果正式训练中途终止，不要
未经检查直接重复此命令。

## 24. 2026-07-22 Step14D c1-s64 正式 validation ablation 进行中

### 24.1 当前服务器状态

用户已经在服务器启动以下命令，当前状态记为 **RUNNING / 尚未完成**：

~~~bash
cd ~/Projects/Generation\ Learning

ARM=highres_c1_s64 \
EPOCHS=100 \
PATIENCE=20 \
BATCH_SIZE=4 \
GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 \
SEED=20260722 \
DEVICE=cuda \
RESUME=1 \
bash code/ultra/14d_64_latent_autoencoder/run_14d_validation_ablation.sh
~~~

固定正式候选 contract：

~~~text
input              = 1×128×128×128
spatial downsample = 2
latent             = 1×64×64×64
base channels      = 24
physical batch     = 4
effective batch    = 4
seed               = 20260722
train/val/test     = 56/10/16（固定 subject split）
~~~

### 24.2 正常完成后应出现的结果

正式训练输出：

~~~text
code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c1_s64/
  best.pt
  best_lesion.pt
  run_config.json
  training_history.json
  training_summary.json
~~~

validation 重建评价：

~~~text
code/ultra/14d_64_latent_autoencoder/evaluation/
  baseline_step14c_c1_s32_val/
  baseline_step14c_c4_s32_val/
  step14d_highres_c1_s64_val/
~~~

逐病例配对比较和 gate：

~~~text
code/ultra/14d_64_latent_autoencoder/evaluation/
  validation_highres_c1_s64_vs_c1_s32/
  validation_highres_c1_s64_vs_c4_s32/
~~~

脚本最后只有在两个 validation gate 均通过时，才会输出：

~~~text
[done] Step14D validation gates passed. The frozen candidate may proceed to final test.
~~~

### 24.3 新对话收到结果后必须检查的项目

1. `run_config.json` 是否仍为 `1×64³`、batch4、base24、seed 20260722；
2. `training_summary.json` 的 `best_epoch`、`epochs_completed` 和 early stopping 状态；
3. 全部 history 指标是否有限，是否存在 NaN、Inf、突然发散或训练崩溃；
4. 正式 checkpoint 是否完整，不能把 smoke checkpoint 当作正式结果；
5. candidate validation CSV 是否恰好包含固定的10个 validation subjects，且无 test subject；
6. 两个 baseline 和 candidate 的 subject ID 是否完全一一对应；
7. 两份 `ablation_summary.json` 中的 `gate.overall_pass`；
8. global MAE、SSIM、lesion MAE、lesion-boundary MAE、gradient/high-frequency 指标及配对置信区间；
9. 查看保存的 reconstruction，确认边缘提升不是噪声、振铃、局部过锐化或病灶对比失真；
10. 把新结果和下一阶段决定继续写回本交接文档。

validation 只用于模型选择。此阶段禁止使用16例 test 指标进行任何候选选择或参数调整。

### 24.4 结果分支

**两个 validation gate 都 PASS：**

- 冻结 `highres_c1_s64` 的架构、checkpoint 和预处理 contract；
- 不再依据 validation 或未来 test 返回调整该候选；
- 然后且仅然后运行一次 final test：

~~~bash
ARM=highres_c1_s64 \
DEVICE=cuda \
bash code/ultra/14d_64_latent_autoencoder/run_14d_final_test.sh
~~~

**任一 validation gate FAIL：**

- 不运行 final test；
- 先区分是代码/数据/评估不完整，还是 c1-s64 的真实容量或重建质量不足；
- 只有在排除技术故障且 validation 证据表明单通道容量不足时，才考虑预先定义的
  `highres_c2_s64`；
- 选择 c2-s64 仍只能使用 validation，不能查看 test 后再决定。

**训练中断或报错：**

- 保存完整终端错误、最后一个 epoch 和输出目录清单；
- 不要直接把 `RESUME=1` 理解为断点续训；当前 wrapper 看到 `best.pt` 就可能跳过训练；
- 在确认正式 run 是否完整前，不运行 compare、final test 或 latent export。

### 24.5 后续完整研究顺序

~~~text
当前正式 c1-s64 训练和 validation
  → validation 双 gate
  → 冻结候选
  → 一次 final test
  → final-test gate
  → 导出 train/val/test 的 64³ latent（normalization 仅由 train 估计）
  → 从头训练兼容 64³ latent 的 diffusion
  → 生成质量与边缘保真评价
  → 回到 Step18 做新的下游有效性验证
~~~

新的 `64³ latent` 不能接旧的 `32³` 或 `16³` diffusion checkpoint。

### 24.6 可直接复制到新对话的接手提示

~~~text
请先完整阅读：
<PROJECT_ROOT>\code\ultra\14c_high_resolution_autoencoder\STEP14C_HANDOFF_ZH.md

当前服务器正在运行 Step14D highres_c1_s64 正式 validation ablation。不要重新设计实验，
不要运行 final test，也不要导出 latent。等我提供训练或 evaluation 结果后，请检查正式
checkpoint、run_config、training_history、training_summary、10例 validation 配对完整性、
两份 ablation_summary gate 和 reconstruction 视觉质量；然后更新同一份中文交接文档，
再根据第24.4节决定 final test 或 c2-s64 分支。
~~~

## 25. 2026-07-22 Step14D c1-s64 正式训练完成

### 25.1 正式训练完成性

本地已收到并检查：

~~~text
code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c1_s64/
  best.pt
  best_lesion.pt
  run_config.json
  training_history.json
  training_summary.json
~~~

结果状态：**正式训练 PASS；validation comparison 尚未确认。**

| 检查项 | 结果 |
|---|---:|
| configured epochs | 100 |
| completed epochs | 100 |
| best total-loss epoch | 89 |
| best validation total loss | 0.068362 |
| best lesion-L1 epoch | 90 |
| best validation lesion L1 | 0.033534 |
| best validation global L1 | 0.026494（epoch 89） |
| best validation boundary L1 | 0.054371（epoch 89） |
| final validation loss | 0.087675 |
| final training loss | 0.067403 |
| non-finite metrics | 0 |

正式 contract 核对无偏移：

~~~text
input              = 1×128×128×128
latent             = 1×64×64×64
spatial downsample = 2
base channels      = 24
physical/effective batch = 4/4
seed               = 20260722
split              = 56/10/16
parameter count    = 282,003
~~~

训练未触发 early stopping，而是在100个 epoch 上限结束。原因不是 early stopping 失效：
最佳总 loss 出现在 epoch 89，到 epoch 100 只有11个 stale epochs，小于 patience=20。
最后一轮 validation loss 比最佳值高，因此后续评价必须使用 `best.pt`，不能使用最后一轮权重。
从 epoch 1 到最佳 epoch，validation total loss 下降约72.19%；epoch 100 又比最佳值高约
28.25%，说明末段存在明显但非发散性的波动，进一步支持使用已保存的最佳 checkpoint。
训练曲线后段存在 validation 波动，但没有数值发散；是否有实际泛化提升只能由固定10例
validation 的逐病例重建指标判断。

### 25.2 当前缺少的结果

当前本地副本中不存在：

~~~text
code/ultra/14d_64_latent_autoencoder/evaluation/
~~~

因此当前不能回答 `c1-s64` 是否优于 `c1-s32` 或 `c4-s32`，也不能判定
`gate.overall_pass`。训练 loss 与 reconstruction MAE/SSIM/gate 不是同一种评价，禁止用
训练 loss 代替正式配对结论。

服务器端应首先检查：

~~~bash
cd ~/Projects/Generation\ Learning

find code/ultra/14d_64_latent_autoencoder/evaluation \
  -maxdepth 2 -type f | sort
~~~

如果服务器已经存在以下目录，将整个 `evaluation/` 同步回本地再检查：

~~~text
baseline_step14c_c1_s32_val/
baseline_step14c_c4_s32_val/
step14d_highres_c1_s64_val/
validation_highres_c1_s64_vs_c1_s32/
validation_highres_c1_s64_vs_c4_s32/
~~~

如果服务器也没有 evaluation，说明 wrapper 只完成了训练或在评价前停止。此时可以重复
正式 validation wrapper；`RESUME=1` 会检测到正式 `best.pt` 并跳过已完成训练，然后继续
evaluation 和 compare：

~~~bash
ARM=highres_c1_s64 \
EPOCHS=100 PATIENCE=20 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 \
DEVICE=cuda RESUME=1 \
bash code/ultra/14d_64_latent_autoencoder/run_14d_validation_ablation.sh
~~~

若脚本最终以非零状态结束但已经生成两份 `ablation_summary.json`，不要立即重跑：这可能
是 validation gate 科学失败而不是程序故障。应先同步并检查报告。

在双 gate 结果确认前：不运行 final test，不训练 c2-s64，不导出 latent。

## 26. 2026-07-22 validation wrapper `run_name` 错误与修复

正式 checkpoint 已存在后重新运行 validation wrapper，服务器输出：

~~~text
[skip] existing candidate checkpoint: code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c1_s64/best.pt
code/ultra/14d_64_latent_autoencoder/run_14d_validation_ablation.sh: line 35: run_name: unbound variable
~~~

该错误不是训练失败，也不是 checkpoint 损坏。根因是脚本启用了 `set -u`，而函数中原来
把三个局部变量写在同一个 `local` 命令中：

~~~bash
local checkpoint="$1" run_name="$2" csv=".../$run_name/reconstruction_metrics.csv"
~~~

Bash 会在该命令执行赋值之前展开右侧，因此构造 `csv` 时 `run_name` 仍被视为未绑定。
本地文件已修复为顺序声明：

~~~bash
local checkpoint="$1"
local run_name="$2"
local csv="code/ultra/14d_64_latent_autoencoder/evaluation/$run_name/reconstruction_metrics.csv"
~~~

需要重新同步到服务器的文件只有：

~~~text
code/ultra/14d_64_latent_autoencoder/run_14d_validation_ablation.sh
~~~

同步后重新运行原 validation 命令。因为 `RESUME=1` 且正式 `best.pt` 已存在，脚本会跳过
已完成的100轮训练，直接执行3组 validation reconstruction evaluation 和2组 paired gate：

~~~bash
cd ~/Projects/Generation\ Learning

ARM=highres_c1_s64 \
EPOCHS=100 PATIENCE=20 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 \
DEVICE=cuda RESUME=1 \
bash code/ultra/14d_64_latent_autoencoder/run_14d_validation_ablation.sh
~~~

预期第一行仍会显示 `[skip] existing candidate checkpoint`，这是正确行为。随后应出现
baseline c1-s32、baseline c4-s32 和 candidate c1-s64 的 evaluation 进度，不应再出现
`run_name: unbound variable`。

## 27. 2026-07-22 Step14D c1-s64 validation 结果与决定

### 27.1 完整性与无泄漏检查

以下三组 validation evaluation 均已完成：

~~~text
baseline_step14c_c1_s32_val
baseline_step14c_c4_s32_val
step14d_highres_c1_s64_val
~~~

核对结果：

| 检查项 | 结果 |
|---|---:|
| 每组病例数 | 10 |
| 三组 subject 顺序 | 完全一致 |
| 重复 subject | 0 |
| 与固定16例 test 重叠 | 0 |
| paired comparison case count | 10 |

固定 validation subjects：

~~~text
014, 101, 109, 178, 234, 290, 336, 373, 440, 447
~~~

### 27.2 c1-s64 validation 绝对结果

| 指标 | mean | SD |
|---|---:|---:|
| MAE | 0.026378 | 0.006602 |
| RMSE | 0.053750 | 0.010510 |
| SSIM3D local | 0.963712 | 0.008294 |
| gradient MAE | 0.016561 | 0.002821 |
| high-frequency MAE | 0.014807 | 0.002828 |
| gradient energy ratio error | 0.110937 | 0.028573 |
| lesion MAE | 0.036533 | 0.015849 |
| lesion-boundary MAE | 0.052235 | 0.029203 |
| lesion contrast ratio error | 0.073711 | 0.066396 |

### 27.3 相比 Step14C c1-s32

Overall gate：**PASS**。

| 指标 | c1-s32 | c1-s64 | 改善 |
|---|---:|---:|---:|
| MAE | 0.048448 | 0.026378 | 45.55% |
| RMSE | 0.107227 | 0.053750 | 49.87% |
| SSIM | 0.874982 | 0.963712 | 10.14% |
| gradient MAE | 0.026326 | 0.016561 | 37.09% |
| high-frequency MAE | 0.020861 | 0.014807 | 29.02% |
| gradient ratio error | 0.265874 | 0.110937 | 58.27% |
| lesion MAE | 0.084533 | 0.036533 | 56.78% |
| lesion-boundary MAE | 0.118249 | 0.052235 | 55.83% |

除 lesion contrast 外，上述核心指标均在10/10病例上改善。lesion contrast error 在5/10
病例改善，但均值仍改善19.78%，其配对95% CI跨0。

### 27.4 相比 Step14C c4-s32

Overall gate：**FAIL**。

| 指标 | c4-s32 | c1-s64 | 改善 |
|---|---:|---:|---:|
| MAE | 0.042331 | 0.026378 | 37.69% |
| RMSE | 0.094196 | 0.053750 | 42.94% |
| SSIM | 0.899486 | 0.963712 | 7.14% |
| gradient MAE | 0.024554 | 0.016561 | 32.55% |
| high-frequency MAE | 0.019822 | 0.014807 | 25.30% |
| gradient ratio error | 0.272109 | 0.110937 | 59.23% |
| lesion MAE | 0.072060 | 0.036533 | 49.30% |
| lesion-boundary MAE | 0.100811 | 0.052235 | 48.19% |
| lesion contrast ratio error | 0.072012 | 0.073711 | -2.36% |

MAE、RMSE、SSIM、gradient、高频、lesion 和 boundary 指标均在10/10病例上改善。
唯一失败项是预设的 `lesion_contrast_closer_to_one`：candidate 比 control 高
`0.001700`，相对差2.36%，配对95% CI 为 `[-0.053023, 0.047091]`，跨越0。
c1-s64 仅在4/10病例的 contrast ratio error 上优于 c4-s32。

这表示没有统计证据证明 c1-s64 的 lesion contrast 真正更差，但预设 gate 按均值执行
严格 non-worse 判断，不能在看到 validation 结果后临时放宽规则。因此科学状态仍是
**边界性 gate FAIL**，不能把它直接送入 final test。

注意：两个比较目录都使用文件名 `GATE_PASS.txt`，但 c4 对比目录中该文件的内容实际是
`FAIL`。判断时必须读取 `ablation_summary.json -> gate.overall_pass` 或文件内容，不能只看
文件名。

### 27.5 视觉检查

validation montage 显示 c1-s64 的脑外缘、脑室边缘和局部纹理明显更接近输入，绝对误差
区域较两种32³ baseline 显著减弱；当前展示切片未见明显振铃、棋盘格或系统性过锐化。
但 montage 只代表有限切片，视觉结果作为定性支持，不能覆盖预设定量 gate。

### 27.6 当前决定

- 不运行 c1-s64 final test；
- 不导出 c1-s64 latent；
- 不查看16例 test 来决定是否接受 c1-s64；
- 不事后修改 c1-s64 已失败的 gate 阈值；
- 进入预先定义的 `highres_c2_s64` fallback，用额外 latent channel 检验病灶对比容量是否不足。

先运行1 epoch c2-s64 smoke：

~~~bash
ARM=highres_c2_s64 \
RUN_NAME=step14d_smoke_c2_s64 \
EPOCHS=1 PATIENCE=1 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 DEVICE=cuda \
OVERWRITE=1 \
bash code/ultra/14d_64_latent_autoencoder/run_train_step14d.sh
~~~

smoke 通过后，正式 c2-s64 validation：

~~~bash
ARM=highres_c2_s64 \
EPOCHS=100 PATIENCE=20 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 \
DEVICE=cuda RESUME=1 \
bash code/ultra/14d_64_latent_autoencoder/run_14d_validation_ablation.sh
~~~

c2-s64 仍只允许使用固定 validation 进行候选选择。只有其双 gate 均 PASS 后，才冻结候选
并运行一次 final test；若 c2-s64 也失败，保留已验证的 c4-s32，不得使用 test 挽救候选。

## 28. 2026-07-22 Step14D c2-s64 validation 双 gate 通过

### 28.1 训练与数据完整性

`step14d_highres_c2_s64` 已完成100个 epoch，最佳 validation total loss 位于 epoch 90：

| 检查项 | 结果 |
|---|---:|
| latent contract | 2×64×64×64 |
| spatial downsample | 2 |
| base channels | 24 |
| physical/effective batch | 4/4 |
| parameter count | 282,149 |
| completed epochs | 100 |
| best epoch | 90 |
| best validation loss | 0.066182 |
| non-finite history values | 0 |

三组 baseline/candidate evaluation 使用相同固定10例 validation，subject 完全对齐、无重复、
与16例 test 零重叠。

### 28.2 c2-s64 validation 绝对指标

| 指标 | mean | SD |
|---|---:|---:|
| MAE | 0.026637 | 0.004696 |
| RMSE | 0.053372 | 0.009276 |
| SSIM3D local | 0.965136 | 0.007907 |
| gradient MAE | 0.016543 | 0.002514 |
| high-frequency MAE | 0.014751 | 0.002508 |
| gradient energy ratio error | 0.114534 | 0.027500 |
| lesion MAE | 0.034677 | 0.014753 |
| lesion-boundary MAE | 0.051315 | 0.031635 |
| lesion contrast ratio error | 0.038960 | 0.037166 |

### 28.3 与两个32³ baseline 的 gate

相比 `c1-s32`：**overall PASS**。

| 指标 | 改善 |
|---|---:|
| MAE | 45.02% |
| RMSE | 50.22% |
| SSIM | 10.30% |
| gradient MAE | 37.16% |
| high-frequency MAE | 29.29% |
| gradient ratio error | 56.92% |
| lesion MAE | 58.98% |
| lesion-boundary MAE | 56.60% |
| lesion contrast ratio error | 57.60% |

相比当前较强 baseline `c4-s32`：**overall PASS**。

| 指标 | 改善 |
|---|---:|
| MAE | 37.07% |
| RMSE | 43.34% |
| SSIM | 7.30% |
| gradient MAE | 32.63% |
| high-frequency MAE | 25.58% |
| gradient ratio error | 57.91% |
| lesion MAE | 51.88% |
| lesion-boundary MAE | 49.10% |
| lesion contrast ratio error | 45.90% |

所有预设检查均为 PASS：global MAE non-inferiority、gradient energy、lesion boundary、
lesion contrast、至少一项 edge metric 严格改善、所需指标完整。

### 28.4 c2-s64 相比 c1-s64 的选择依据

c2 并不是全面显著优于 c1，而是在保持相同清晰度等级时解决了 c1 的唯一 gate 障碍：

| 指标 | c1-s64 | c2-s64 | c2表现 |
|---|---:|---:|---|
| MAE | 0.026378 | 0.026637 | 轻微高0.98% |
| RMSE | 0.053750 | 0.053372 | 更低0.70% |
| SSIM | 0.963712 | 0.965136 | 更高0.15% |
| lesion MAE | 0.036533 | 0.034677 | 更低5.08% |
| boundary MAE | 0.052235 | 0.051315 | 更低1.76% |
| contrast error | 0.073711 | 0.038960 | 更低47.15% |

c2 在10例中有8例 lesion MAE 更好、7例 boundary 更好、7例 contrast error 更好。
视觉 montage 显示 c1 与 c2 均保持64³ latent 带来的清晰边缘和纹理优势，c2 未出现新增
振铃、棋盘格或过锐化。c2 的核心价值是病灶保真和严格 gate 完整通过。

### 28.5 候选冻结与下一步

在不查看 test 的前提下，现正式冻结：

~~~text
candidate checkpoint = code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt
input                = 1×128³
latent               = 2×64³
spatial downsample   = 2
base channels        = 24
seed                 = 20260722
checkpoint selection = fixed validation total loss, epoch 90
~~~

下一步只运行一次 final test：

~~~bash
cd ~/Projects/Generation\ Learning

ARM=highres_c2_s64 \
DEVICE=cuda \
bash code/ultra/14d_64_latent_autoencoder/run_14d_final_test.sh
~~~

final test 只与预先指定的 `c4-s32` baseline 进行一次配对确认。运行后无论 PASS/FAIL，均不
允许依据 test 返回修改 c2 架构、loss、checkpoint、seed 或 gate。只有 final-test gate
PASS 后，才允许运行 `run_export_step14d_latents.sh`。

## 29. 2026-07-22 Step14D c2-s64 一次性 final test PASS

### 29.1 test 完整性

冻结的 checkpoint：

~~~text
code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt
~~~

已在固定16例 Step18 test 上使用 deterministic posterior mean (`mu`) 完成评价，latent
shape 为 `2×64×64×64`。candidate 与预先指定的 `step14c_highres_c4_s32` baseline：

- 均为16例；
- subject ID 和顺序完全一致；
- 无重复病例；
- 未改变冻结 checkpoint、架构、seed 或 gate。

固定 test subjects：

~~~text
001, 002, 069, 077, 125, 272, 275, 302,
306, 310, 393, 415, 436, 449, 455, 457
~~~

### 29.2 c2-s64 test 绝对指标

| 指标 | mean | SD |
|---|---:|---:|
| MAE | 0.024347 | 0.003651 |
| RMSE | 0.053835 | 0.006461 |
| SSIM3D local | 0.966737 | 0.005249 |
| gradient MAE | 0.016386 | 0.001994 |
| high-frequency MAE | 0.014626 | 0.001939 |
| gradient energy ratio error | 0.117077 | 0.026085 |
| lesion MAE | 0.040356 | 0.020047 |
| lesion-boundary MAE | 0.046936 | 0.020763 |
| lesion contrast ratio error | 0.096249 | 0.146363 |
| nonlesion foreground MAE | 0.022684 | 0.003744 |

### 29.3 相比 c4-s32 的最终配对结果

Final-test overall gate：**PASS**。

| 指标 | c4-s32 | c2-s64 | 改善 | paired delta 95% CI |
|---|---:|---:|---:|---:|
| MAE | 0.039926 | 0.024347 | 39.02% | [-0.017163, -0.013955] |
| RMSE | 0.092937 | 0.053835 | 42.07% | [-0.041274, -0.036878] |
| SSIM | 0.909073 | 0.966737 | 6.34% | [0.053434, 0.062116] |
| gradient MAE | 0.024087 | 0.016386 | 31.97% | [-0.008337, -0.007069] |
| high-frequency MAE | 0.019497 | 0.014626 | 24.98% | [-0.005196, -0.004550] |
| gradient ratio error | 0.267160 | 0.117077 | 56.18% | [-0.161214, -0.138875] |
| lesion MAE | 0.082521 | 0.040356 | 51.10% | [-0.050719, -0.035098] |
| lesion-boundary MAE | 0.096943 | 0.046936 | 51.58% | [-0.058785, -0.041976] |
| contrast ratio error | 0.134303 | 0.096249 | 28.33% | [-0.089769, 0.014723] |

全部预设 gate 均为 PASS：global MAE、gradient energy、lesion boundary、lesion contrast、
至少一项 edge metric 严格改善、所需指标完整。除 contrast CI 跨0外，其余主要改善的
paired CI 均不跨0。contrast 的均值仍更接近1，因此按预设 non-worse gate 通过。

subject 449 的 lesion contrast ratio 为1.5869，是 candidate contrast SD 较大的主要来源，
应在后续论文局限性或病例级质控中保留说明；它不改变预设总体 gate 的结果，也不允许
在 test 后据此返回调模型。

### 29.4 视觉结果

test montage 与 validation 结论一致：c2-s64 的脑外缘、脑室、内部组织纹理及不规则结构
明显比 c4-s32 更接近原图，绝对误差减弱；展示切片未见系统性振铃、棋盘格或过锐化。

### 29.5 最终决定与下一步

`highres_c2_s64` Autoencoder 正式晋级。模型、checkpoint、normalization contract 和 fixed
split 全部保持冻结。允许执行 train/val/test latent export：

~~~bash
cd ~/Projects/Generation\ Learning

ARM=highres_c2_s64 \
DEVICE=cuda \
bash code/ultra/14d_64_latent_autoencoder/run_export_step14d_latents.sh
~~~

导出时 normalization 统计量必须只由 train split 估计，再原样应用到 val/test，禁止数据
泄漏。导出完成后需检查病例数56/10/16、latent shape `2×64³`、finite values、subject
mapping、normalization metadata 和 gate provenance。新的64³ latent 与旧32³/16³ diffusion
checkpoint 不兼容，后续 diffusion 必须从头训练。

## 30. 2026-07-22 冻结 latent 导出完成与 diffusion 前置决定

导出目录：

~~~text
code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/
  reencoded_latents.pt
  reencoded_latent_metadata.csv
  reencoded_latent_summary.json
~~~

完整性检查：

| 检查项 | 结果 |
|---|---:|
| total cases | 82 |
| train / val / test | 56 / 10 / 16 |
| unique subjects | 82 |
| duplicate subjects | 0 |
| missing subject ID | 0 |
| latent source | deterministic mu |
| per-case latent shape | 2×64×64×64 |
| train channel mean | [0.090269, -0.316979] |
| train channel std | [0.635888, 0.742221] |
| global min / max | -5.648892 / 5.523196 |

normalization contract 明确来自 train split，后续必须原样应用于 val/test。导出摘要原先沿用
旧的 `4×32³` warning 文案，本地已修正为动态 contract；该问题只影响说明文字，不影响已
导出的 tensor、metadata 或统计量。

### 30.1 不能直接运行旧 Step16

现有 Step16 数据和 trainer 有两个阻断性不兼容：

1. 旧 condition payload 的空间尺寸为 `2×16³`，新 latent 为 `2×64³`；
2. 旧 trainer 使用 `val_fraction` 对全部病例随机重拆，可能把固定16例 test 用于训练，
   违反当前固定 `56/10/16` protocol。

因此禁止直接运行：

~~~text
code/ultra/16_label_conditioned_diffusion/run_train_step16_from_step12.sh
~~~

也禁止加载任何旧16³或32³ diffusion checkpoint。

### 30.2 下一阶段必须先实现

下一阶段应新建独立目录（建议 `code/ultra/16b_64_latent_diffusion/`），完成：

1. 按 subject ID 对齐82例 latent 和 lesion/foreground conditions；
2. 把 condition 以明确的 nearest/mask-preserving 规则对齐至64³；
3. 保留固定56/10/16 split，训练只使用56例，checkpoint selection 只使用10例 val；
4. 从导出 payload 读取并验证 train-only channel normalization；
5. 架构兼容输入2通道64³，并采用显存可承受的多尺度3D diffusion；
6. 先做1–2 epoch smoke，再正式训练；
7. 在生成阶段用冻结 c2-s64 decoder 解码，不能使用旧 Step14B decoder；
8. diffusion 模型和 sampler 必须从头训练/运行。

当前最优下一步不是直接长训练，而是先完成 Step16B 的代码设计、condition audit 和 GPU
smoke。完成前不应给出旧 Step16 的训练命令作为正式指令。
## 31. 2026-07-22 Step16B：2×64³ latent diffusion 代码已完成，等待服务器分阶段运行

### 31.1 冻结输入与不可复用项

Step14D 已冻结为：

```text
code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt
```

latent export 已冻结为 82 例、`train/val/test = 56/10/16`、每例 `2×64×64×64`、deterministic
posterior mean (`mu`)，normalization 只来自 train。旧 Step16 的 `2×16³` condition、旧随机重拆
trainer 和任何旧 diffusion checkpoint 均不可复用。

### 31.2 新代码目录与科学合同

新建：

```text
code/ultra/16b_64_latent_diffusion/
```

包含数据构建/审计、显存受控的 full-volume 3D conditional U-Net、EMA、固定 validation noise、
严格 resume、DDIM+CFG sampler 及五个服务器 wrapper。核心合同：

- latent 和 condition 均为 `[N,2,64,64,64]`；
- lesion 使用 128³ binary mask 的 factor-2 max pooling；
- foreground 使用与冻结 Autoencoder 完全一致的逐例 percentile normalization、center crop/pad、
  `image > -0.95`，再 factor-2 average pooling 和阈值 0.25；
- 训练只读 56 train，best 只由固定 10 val 选择，16 test 在训练和 checkpoint selection 中锁定；
- sampler 默认锁定 test，只有模型和 validation sampling protocol 冻结后才能显式 `ALLOW_TEST=1`；
- decoder 固定使用 Step14D c2-s64 checkpoint；生成 NIfTI 仍处于 Autoencoder 的 `[-1,1]` 归一化空间，
  不应误称为物理 ADC 单位。

### 31.3 本地静态验证结果

- 五个 Python 脚本 `py_compile`：PASS；
- 五个 shell wrapper 使用 `bash -n`：PASS（服务器/本地 Git Bash）；
- 3D U-Net 单步 CUDA forward/backward：PASS，`base_channels=24`、输入/输出为 `2×64³`；
- 当前 Windows 工作区没有与服务器 `infants` 环境相同的 PyTorch runtime，因此完整 dataset build、
  DataLoader smoke 和长训练必须在服务器执行。

### 31.4 服务器执行顺序（不得跳步）

```bash
cd ~/Projects/Generation\ Learning
conda activate infants
bash code/ultra/16b_64_latent_diffusion/run_build_dataset.sh
bash code/ultra/16b_64_latent_diffusion/run_audit_dataset.sh
cat code/ultra/16b_64_latent_diffusion/audit/conditioned_dataset/AUDIT_PASS.txt
```

只有该文件内容为 `PASS`，才运行：

```bash
RUN_NAME=step16b_smoke_c2s64 \
BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=2 BASE_CHANNELS=24 \
DEVICE=cuda bash code/ultra/16b_64_latent_diffusion/run_smoke.sh
```

smoke 的 `training_summary.json`、显存和输出请先回传检查，再执行正式 600 epoch 训练。正式命令已
记录在 `code/ultra/16b_64_latent_diffusion/README_ZH.md`，不得在 dataset audit 或 smoke 之前运行。

### 31.5 2026-07-22 Step16B GPU smoke checkpoint 已生成

服务器截图确认 `step16b_smoke_c2s64` 已完成最小训练并生成：

```text
checkpoints/best.pt
checkpoints/epoch_0001.pt
```

已确认的 smoke 合同：

| 项目 | 结果 |
|---|---:|
| normalization fit split | train |
| latent mean | [0.0902685, -0.3169795] |
| latent std | [0.6358876, 0.7422209] |
| effective batch size | 2（physical 1 × accumulation 2） |
| test used for training | false |
| parameter count | 4,388,378 |
| best checkpoint | 已生成，约68 MB |

随后首次启动正式 run 时误设了 `RESUME=1`，因此按设计报错：目标目录不存在 `latest.pt`。
这不是模型或数据失败。该次命令还误设 `BATCH_SIZE=4`；由于 smoke 只验证了 physical batch 1，
正式训练必须先使用 `BATCH_SIZE=1`、accumulation 4。首次启动不得使用 `RESUME=1`；只有正式
run 已至少完成一个 epoch 并生成 `latest.pt` 后，才允许断点续训。

## 32. 2026-07-22 Step16B c2-s64 diffusion 正式600 epoch 训练完成

### 32.1 正式 run 与完整性

```text
run       = step16b_c2s64_bc24_v1
status    = complete
epochs    = 600 / 600
best      = epoch 600
best val  = 0.0356735706 fixed-noise weighted MSE
checkpoint= code/ultra/16b_64_latent_diffusion/outputs/step16b_c2s64_bc24_v1/checkpoints/best.pt
```

训练合同核对：

| 项目 | 结果 |
|---|---:|
| latent / condition | 2×64×64×64 / 2×64×64×64 |
| train / val / test | 56 / 10 / 16 |
| physical / effective batch | 1 / 4 |
| base channels / parameters | 24 / 4,388,378 |
| learning rate | 1e-4 |
| diffusion timesteps | 1000 |
| EMA | 0.999 |
| train-only normalization | PASS |
| test used for training | false |

`latest.pt`、`best.pt` 以及 epoch 25 至600每25轮一次的周期 checkpoint 均存在；best 和 latest
均约70 MB。正式 run 未发生 early stopping，而是在最大 epoch 600 到达当前 best。

### 32.2 收敛分析

| epoch | train random-noise MSE | fixed EMA val MSE |
|---:|---:|---:|
| 1 | 0.960068 | 0.999814 |
| 100 | 0.054569 | 0.151861 |
| 200 | 0.063114 | 0.051889 |
| 300 | 0.041890 | 0.041990 |
| 400 | 0.046607 | 0.038570 |
| 500 | 0.025284 | 0.036897 |
| 550 | 0.040386 | 0.036179 |
| 575 | 0.044275 | 0.035927 |
| 600 | 0.032923 | 0.035674 |

固定 validation MSE 在599个相邻 epoch 中全部下降，无一次反弹；epoch 1→600 改善96.43%，
500→600 改善3.32%，550→600 改善1.40%，575→600 改善0.70%。结果表明训练稳定且已进入
缓慢收敛区，但 best 落在最后一轮，不能声称 patience 已证明完全平台化。

train 指标来自在线模型、随机 timestep/噪声和 condition dropout；validation 指标来自 EMA 模型
和固定 timestep/噪声，两者不构成普通监督学习意义下可直接比较的 train–val generalization gap。
当前可确认的是：无 NaN/Inf、fixed validation 持续改善、checkpoint selection 合同正确、test 未泄漏。

### 32.3 当前决策

epoch 600 `best.pt` 暂时冻结为 Step16B 首个生成候选。下一步先进行一次 validation-only sampler
smoke，确认 DDIM、EMA checkpoint 和冻结 c2-s64 decoder 能完整生成 NIfTI。当前禁止使用 test
condition，也不应在看到 test 后继续训练。是否把上限从600延长，应只依据预先记录的 validation
规则和生成质量决定；在完成首次 validation sampling 之前不盲目续训。

## 33. 2026-07-22 Step16B 首次 validation generation：技术 PASS、质量 FAIL

### 33.1 Sampling contract

```text
subject              = validation 014
diffusion checkpoint = step16b_c2s64_bc24_v1 epoch-600 best.pt
weights              = EMA
decoder              = frozen Step14D highres_c2_s64 best.pt
DDIM steps           = 50
guidance scale       = 1.5
seed                 = 20260723
output               = 1×128×128×128, spacing 1×1×1
```

Sampler 全链路成功，NIfTI finite fraction 为1，强度在 `[-1,1]`，latent、decoder 和 validation
subject 合同正确；没有使用 test。这只能判定技术完整性 PASS，不能判定生成质量 PASS。

### 33.2 定量与视觉 QC

新增依赖较轻的 QC 脚本：

```text
code/ultra/16b_64_latent_diffusion/scripts/evaluate_generated_nifti.py
```

输出：

```text
code/ultra/16b_64_latent_diffusion/samples/step16b_val014_ddim50/qc/
  sample_qc.json
  real_vs_generated_lesion_views.png
```

| 指标 | generated | real normalized | generated / real |
|---|---:|---:|---:|
| gradient energy | 0.028420 | 0.027058 | 1.0503 |
| high-frequency energy | 0.008953 | 0.011050 | 0.8102 |
| absolute lesion-ring contrast | 0.140407 | 0.225768 | 0.6219 |
| foreground SD | 0.496664 | 0.476738 | 1.0418 |

generated 在真实 foreground 外部偏离背景值 `-1` 的平均绝对距离为0.4352，外部高于 `-0.95`
的泄漏比例为81.40%。虽然全局 gradient energy 接近真实图像，但视觉上主要由错误团块边缘贡献，
不能解释为真实纹理恢复。高频能量仍低约18.98%，病灶–周边对比低约37.81%。

三视图显示生成脑形和内部结构明显团块化、边界不规则、存在底部条带/外部信号泄漏，解剖结构
未达到可接受水平。因此本次 `DDIM50, guidance=1.5` 的生成质量 gate 为 **FAIL**。

### 33.3 当前决策

- 禁止进入 test generation；
- 禁止把当前图像加入 Step18 synthetic training；
- 暂不因单个采样结果立即重训 diffusion；
- 先在同一 validation subject、同一 seed、同一 checkpoint 上做受控 `DDIM steps × guidance`
  采样消融，以区分采样器设置问题和模型问题；
- 若增加 DDIM steps、取消额外 guidance 后仍保持解剖崩坏，则判定当前 diffusion 模型/condition
  设计不足，再进入模型层面的改造。

## 34. 2026-07-22 Guidance ablation：1.0 未修复生成崩坏

保持 subject 014、epoch-600 EMA checkpoint、DDIM50、seed 20260723 和冻结 decoder 不变，只把
guidance scale 从1.5改为1.0。两者均为 validation-only。

| 指标 | guidance 1.5 | guidance 1.0 | 判断 |
|---|---:|---:|---|
| gradient / real | 1.0503 | 1.0863 | 略增，但主要仍为错误结构边缘 |
| high-frequency / real | 0.8102 | 0.8620 | 略改善，仍低13.80% |
| lesion-ring contrast | 0.140407 | 0.091094 | 恶化35.12% |
| lesion contrast / real | 0.6219 | 0.4035 | 明显恶化 |
| background distance from -1 | 0.4352 | 0.4735 | 恶化8.80% |
| outside-foreground leak | 81.40% | 89.91% | 恶化8.51个百分点 |

三视图中团块化、脑形失真、底部条带和解剖结构缺失几乎未改变。因此“guidance 1.5 过强”
不是当前失败的主要原因；相反，1.5 在该病例上对病灶对比和背景约束还有一定帮助，但两组均未
通过生成质量 gate。

下一受控实验保持 guidance=1.0，只把 DDIM steps 从50增加到200。若200步仍无明显结构恢复，
就可以较有把握地排除“50步过少”并转向 diffusion architecture / training objective / condition
约束改造。当前继续禁止 test 和 Step18 synthetic 使用。

## 35. 2026-07-22 DDIM200 ablation：增加采样步数未恢复解剖结构

保持 validation subject 014、guidance=1.0、seed、epoch-600 EMA checkpoint 和冻结 decoder 不变，
只把 DDIM steps 从50增加到200。

| 指标 | DDIM50 | DDIM200 | 结论 |
|---|---:|---:|---|
| gradient / real | 1.0863 | 1.1013 | 增加1.38%，主要仍来自错误边缘 |
| high-frequency / real | 0.8620 | 0.8817 | 小幅改善，仍低11.83% |
| lesion-ring contrast | 0.091094 | 0.091356 | 仅改善0.29%，无实质变化 |
| lesion contrast / real | 0.4035 | 0.4046 | 无实质变化 |
| background distance from -1 | 0.4735 | 0.4788 | 略恶化 |
| outside-foreground leak | 89.91% | 90.29% | 略恶化0.38个百分点 |

三视图中的脑形崩坏、团块化、内部结构缺失和底部伪影与DDIM50几乎一致。因此可基本排除
“50步采样不足”是当前失败主因；继续增加至500/1000步缺少科学收益依据。

当前已排除两个简单采样解释：

1. guidance 1.5 过强不是主因；
2. DDIM50 步数过少不是主因。

下一步不再盲调 sampler，而是进行 latent manifold audit：比较 sampled normalized/raw latent 与
82例真实 mu latent（尤其56例train）的逐通道分布、极值/分位数、空间频谱、最近邻距离和 decoder
扰动稳定性。若 sampled latent 明显离群，则问题主要在 Step16 diffusion；若真实 mu 加很小扰动也
导致 decoder 崩坏，则 Step14 重建结论仍有效，但其 latent generative robustness 不足。

## 36. 2026-07-22 Latent manifold + decoder robustness 诊断代码完成

新增：

```text
code/ultra/16b_64_latent_diffusion/scripts/diagnose_latent_generation.py
code/ultra/16b_64_latent_diffusion/run_latent_generation_diagnostic.sh
```

该诊断针对 DDIM50/200 与 guidance 1.0/1.5 均未恢复解剖结构后的根因定位，不再调整 sampler。
科学合同：

1. 真实参照只使用56 train和10 validation；test tensor虽保留在冻结payload中，但不进入任何统计、
   距离、阈值或决策；
2. 验证 sampled normalized latent 与 raw latent、train-only mean/std 的反归一化一致性；
3. 同时报告16³ pooled latent和完整2×64³ latent的generated→train nearest-neighbor RMS；
4. 使用真实 validation→train nearest distance作为非泄漏对照，避免凭绝对距离主观判断；
5. 比较逐通道分位数、极端值比例、channel correlation、gradient和high-frequency energy；
6. 对 validation subject 014真实mu加入同一固定Gaussian方向、sigma 0/0.01/0.02/0.05/0.1/0.2
   倍train channel std，并用冻结c2-s64 decoder解码；
7. 输出全局、foreground、lesion、boundary、gradient误差、相对mu重建变化、NIfTI和轴位montage。

本地静态检查：Python `py_compile` PASS，shell `bash -n` PASS。本地无服务器PyTorch runtime，
需把新增两个文件同步到服务器后运行：

```bash
cd ~/Projects/Generation\ Learning
conda activate infants
bash code/ultra/16b_64_latent_diffusion/run_latent_generation_diagnostic.sh
```

预期输出目录：

```text
code/ultra/16b_64_latent_diffusion/audit/latent_generation_step16b_v1/
```

诊断完成前继续禁止test generation、Step18 synthetic使用和盲目重训Step14/Step16。

## 37. 2026-07-22 Latent manifold 与 Decoder robustness 诊断结果

诊断完整运行，`test_used=false`，距离参照只使用56 train和10 validation。三组 sampled latent 的
raw/normalized反变换最大误差均为0，排除 latent normalization 或反归一化实现错误。

### 37.1 Generated latent 的空间联合分布离群

真实 validation→train 完整2×64³ nearest RMS：median 0.861622、p95 0.955981、max 0.975267。

| sample | pooled16³ NN RMS | pooled vs val median | full64³ NN RMS | full percentile | full vs val median |
|---|---:|---:|---:|---:|---:|
| DDIM50, g=1.5 | 0.588278 | 1.540 | 0.985119 | 100% | 1.158 |
| DDIM50, g=1.0 | 0.584023 | 1.529 | 0.958036 | 90% | 1.126 |
| DDIM200, g=1.0 | 0.588436 | 1.540 | 0.964904 | 90% | 1.134 |

三组 pooled distance 全部超过真实validation最大值0.507500，说明主要异常集中在低频空间结构，
与三视图中的脑形/解剖团块化一致。完整分辨率距离为validation上尾部或范围外；增加DDIM steps
没有把样本拉回manifold。

生成latent的全局mean/std和channel correlation并未完全崩坏，但局部极值与空间导数异常：例如
channel 0最小值达到-10.61至-13.01，而train最小值为-4.34；`|z|>5`比例约为train的2–3.3倍。
这解释了为什么只看global mean/std或noise MSE会误判训练成功。

### 37.2 冻结 Step14D Decoder 对局部扰动稳定

validation subject 014真实mu baseline：MAE 0.026275、lesion MAE 0.020048、boundary MAE
0.033205，重建与既有Step14D验证结论一致。

| noise sigma（train std） | total MAE | 相对baseline输出变化MAE | lesion MAE | boundary MAE |
|---:|---:|---:|---:|---:|
| 0 | 0.026275 | 0 | 0.020048 | 0.033205 |
| 0.01 | 0.026286 | 0.000610 | 0.020073 | 0.033216 |
| 0.02 | 0.026340 | 0.001221 | 0.020144 | 0.033274 |
| 0.05 | 0.026688 | 0.003052 | 0.020638 | 0.033709 |
| 0.10 | 0.027645 | 0.006103 | 0.022328 | 0.035208 |
| 0.20 | 0.030344 | 0.012203 | 0.027987 | 0.040160 |

1%/2%扰动影响极小，20%扰动后轴位脑结构仍完整，未出现Step16生成中的团块崩坏。由此排除
“Step14 Decoder对微小latent误差极端脆弱”作为主要原因。

### 37.3 当前根因判断与边界

当前主要失败点是 Step16B diffusion 没有学到真实latent的低频空间联合分布，而不是Step14D
重建失败、normalization错误、guidance过强或DDIM步数不足。Step14D的重建和局部生成鲁棒性均
得到支持，不应回退或重训。

但以上generation/manifold结果仍来自同一validation subject 014和同一初始seed；014病灶占比
7.12%，在10例validation中属于较高负荷。正式决定新架构前，应追加低/中/高病灶负荷的
validation-only分层复现（建议447、440、234），确认失败不是单病例现象。继续禁止test和Step18。

## 38. 2026-07-23 Sampling condition payload 损坏与稳健性修复

分层validation采样447/440/234均在图像生成前失败，三次相同错误：

```text
PyTorchStreamReader failed reading zip archive: failed finding central directory
```

错误发生在加载：

```text
code/ultra/16b_64_latent_diffusion/conditioned_dataset/step16b_conditioned_latents.pt
```

该错误证明采样进程在当时读取到的文件流缺少zip central directory，不是diffusion checkpoint、
Decoder、subject condition或采样算法失败；但不能仅据该错误断言文件当前仍持续损坏。既有模型
已完成训练，故无需重训。

代码已改进：

1. dataset builder改为先写隐藏临时文件，完成后原子替换正式payload；
2. 同时生成约164 MB的sampling-only `step16b_conditions_only.pt`；
3. sampler默认加载condition-only文件，不再为采样读取约516 MB训练payload；
4. sampler强制检查82例、2×64³、finite、binary和lesion/foreground通道顺序；
5. 后续同步只同步代码，不再覆盖服务器的conditioned_dataset、outputs、samples和audit结果目录。

修改文件：

```text
code/ultra/16b_64_latent_diffusion/scripts/build_conditioned_dataset.py
code/ultra/16b_64_latent_diffusion/scripts/sample_diffusion.py
code/ultra/16b_64_latent_diffusion/run_sample.sh
```

静态验证：Python `py_compile` PASS；shell `bash -n` PASS。是否需要重建dataset应先由服务器当前
文件的SHA256和直接`torch.load`结果决定；无需修改或重新训练Step16B checkpoint。

### 38.1 本地归档完整性复核与结论修正

用户说明本地文件直接从服务器下载。随后对本地
`step16b_conditioned_latents.pt` 做了独立zip/CRC复核：

```text
size        = 515,925,765 bytes
zip entries = 12
zip test    = PASS（testzip=None）
header      = PK\x03\x04
EOCD tail   = PK\x05\x06
SHA256      = 9D6D739D453DE5A66EA6F54F8ACB78B9D07F8F116866BE9386EF473EE9A75BB3
```

因此本地副本确定不是截断zip。先前“服务器文件持续损坏/同步覆盖”为过强推断，现修正为：采样
发生时进程读到的服务器文件流不完整，可能是当时存在并发复制/写入、服务器路径下文件版本不同，
或短暂文件系统读取状态。下一步先在服务器比较SHA256并直接`torch.load`；若两项均PASS，不重建
dataset，直接重跑采样。原子写入与sampling-only payload改进仍保留，用于降低未来大文件风险。

### 38.2 服务器当前文件确认被截断

服务器现场检查：

```text
server size   = 38,036,480 bytes
expected size = 515,925,765 bytes
retained      = 7.37%
server SHA256 = C3082CDF45B9BFA2D1EA6A4A0031B7EF5477F3F41039D89AEC70C7BA1774F05D
valid SHA256  = 9D6D739D453DE5A66EA6F54F8ACB78B9D07F8F116866BE9386EF473EE9A75BB3
torch.load    = failed finding central directory
```

因此最终事实是：本地下载副本完整有效，但服务器当前同一路径文件在下载之后或其他文件操作期间
被截断。该文件仅剩约7.37%，末尾central directory丢失，三次采样失败原因已确定。服务器磁盘
仍有约33 GB可用，允许安全重建。修复只需重新构建condition payload并重跑audit；diffusion和
autoencoder checkpoint均不受影响，无需重训。

### 38.3 新版 sampler 已同步，但 condition-only payload 尚未构建

服务器随后报错：

```text
FileNotFoundError: step16b_conditions_only.pt
```

这说明新版 `run_sample.sh` / sampler 已成功同步并开始使用轻量sampling payload，但新版builder
尚未运行，因此文件不存在。该错误发生在推理开始前，不是模型、checkpoint或condition内容失败。
正确修复顺序为：新版builder `OVERWRITE=1`重建 → 完整dataset audit PASS → 验证condition-only
可加载 → 重跑validation sampling。无需重训Step14D或Step16B。

## 39. 2026-07-23 Step16B 分层 validation 复现：生成质量正式 FAIL

condition-only payload 修复后，预先指定的低/中/高病灶负荷 validation 病例均成功完成采样与
统一 QC。三例都只使用 validation，不涉及 test；除 subject condition 外，checkpoint、seed、
sampler 和 decoder 均保持不变：

```text
diffusion checkpoint = step16b_c2s64_bc24_v1 epoch-600 best.pt
weights              = EMA
decoder              = frozen Step14D highres_c2_s64 best.pt
DDIM steps           = 50
guidance scale       = 1.5
seed                 = 20260723
latent / decoded     = 2×64³ / 1×128³
split                = validation only
```

### 39.1 分层病例与定量 QC

| subject | 层级 | lesion voxels | 全体积占比 | gradient/real | high-frequency/real | generated lesion contrast | real lesion contrast | 旧阈值外高于-0.95 | 旧阈值外偏离-1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 447 | 低负荷 | 280 | 0.013% | 1.0613 | 0.6703 | 0.1941 | 0.0763 | 67.02% | 0.2823 |
| 440 | 中负荷 | 6,448 | 0.307% | 0.8794 | 0.5566 | 0.1532 | 0.0767 | 74.24% | 0.2836 |
| 234 | 高负荷 | 291,672 | 13.91% | 0.8594 | 0.6268 | 0.2075 | 0.3724 | 98.17% | 0.6985 |

这里的 `sample_qc.json status=PASS` 仅表示 shape、spacing、finite 和输出文件等技术合同通过，
不是生成质量 PASS。该任务是条件生成而非配对重建，因此没有使用不适当的 voxelwise MAE/SSIM
来评价随机生成图像。

三例生成图的高频能量只达到对应真实图的55.66%–67.03%。低/中负荷病例的病灶—周围环
绝对对比约为真实图的2.54倍和2.00倍，表现为局部对比过强；高负荷病例仅为真实图的55.71%，
表现为条件效应不足。病灶负荷变化与生成对比变化不一致，说明模型没有稳定学到病灶条件与图像
表现之间的关系。表中最后两列来自旧的 `real_normalized > -0.95` 阈值；后续审计证明该阈值并非
脑组织/脑外划分，因此不能再解释成“脑外泄漏”，只保留为历史原始数值，不参与后续 gate。

### 39.2 盲于定量阈值之外的视觉检查

三例 QC montage 均已人工检查：

```text
code/ultra/16b_64_latent_diffusion/samples/step16b_val447_ddim50_g1p5/qc/real_vs_generated_lesion_views.png
code/ultra/16b_64_latent_diffusion/samples/step16b_val440_ddim50_g1p5/qc/real_vs_generated_lesion_views.png
code/ultra/16b_64_latent_diffusion/samples/step16b_val234_ddim50_g1p5/qc/real_vs_generated_lesion_views.png
```

低、中、高三层均可见：脑轮廓不规则或压缩变形、脑室和深部组织结构丢失、纹理团块化、脑外
信号扩散。subject 447 和 440 并未因病灶负荷较低而恢复正常解剖；subject 234 虽保留粗略脑形，
但内部组织层次明显不足，且高负荷病灶条件没有形成与真实病例相称的空间—强度组织。故失败不是
subject 014 的单病例或高病灶负荷特例。

### 39.3 与既有根因审计的合并结论

当前证据链为：

1. Step14D c2-s64 配对重建、一次性 final test 和 decoder robustness 均 PASS；
2. sampled latent 的 normalization inversion 最大误差为0；
3. guidance 1.5→1.0 和 DDIM50→200 均未恢复结构；
4. 三组 sampled latent 的 pooled16³ nearest distance 全部超过真实 validation 最大值，低频空间
   联合分布离群；
5. 本次低/中/高病灶负荷 validation 分层均复现相同解剖失败。

因此，当前最有证据支持的根因是两个同时存在的问题：Step16B 直接在仅56例训练数据上学习完整
`2×64³` 高维 latent 的低频空间联合分布失败；旧 `foreground` 条件又退化成近常数，未向网络
提供有效解剖支持。不是 Step14D 重建失败、decoder 对微扰脆弱、归一化错误、guidance 过强、
DDIM 步数不足或单病例偶然性。固定 validation MSE 持续下降只能证明噪声预测目标在固定验证噪声
上改善，不能替代条件反向采样的解剖质量验证。

### 39.4 正式决策与下一阶段

- Step14D `highres_c2_s64/best.pt` 继续冻结，不回退、不重训；
- Step16B 训练和技术链路记为完成，但 generation quality gate 正式记为 **FAIL**；
- 不再继续盲调 Step16B guidance、DDIM steps 或追加 epoch；
- 禁止 Step16B test generation，禁止把当前样本用于 Step18 synthetic augmentation；
- 下一阶段建立独立 Step16C，优先验证多尺度/分层生成：先学习低分辨率、低频解剖 latent，
  再在其条件下生成 `64³` 高频残差；
- Step16C 仍只使用56 train训练、10 validation选型；16 test 在模型和阈值完全冻结前保持封存。

本节是当前阶段的正式停止/转向记录。Step16C 的具体网络、目标函数和 gate 必须在看到任何新
validation结果前写入代码和配置，避免事后选择性调参。

## 40. 2026-07-23 Step16B 条件语义纠错与 Step16C Phase A 实施

### 40.1 旧 foreground 条件和旧 QC 指标的语义纠错

对 `condition_audit.csv` 的82例独立复核发现：

```text
foreground_fraction_64 min    = 0.988705
foreground_fraction_64 median = 0.995743
foreground_fraction_64 mean   = 0.995477
foreground_fraction_64 max    = 1.000000
```

旧规则为逐例P1/P99归一化后 `image > -0.95`。处理后图像的空白零值映射后约为
`-0.8700` 至 `-0.6583`，仍高于 `-0.95`，因此空白和零填充被错误纳入 foreground。该通道
近似常数，不能向 Step16B 提供脑轮廓；相应地，旧 QC 的 `outside_foreground` 只是最低强度尾部，
不是解剖学脑外区域。故第33–39节中依赖这一阈值的“脑外泄漏”解释撤回，原始数值仅作历史记录。

以下结论不受该纠错影响：

1. 三视图中的脑形变形、内部解剖丢失和团块伪影由图像本身直接可见；
2. 高频能量不足和病灶对比不稳定仍由有效定量值支持；
3. sampled latent 的 pooled16³ 距离全部超过真实 validation 范围；
4. Step14D 重建与 decoder robustness 仍 PASS，不回退；
5. Step16B generation quality 仍为 FAIL。

### 40.2 Step16C 的严格投影分解已经冻结

对 Step14D train-only 标准化 latent `x` 定义：

```text
D(x) = avg_pool3d(x, kernel=4, stride=4)       # 2×16³
U(l) = nearest repeat-interleave(l, factor=4)  # 2×64³
P    = U D
Q    = I - P
low  = D(x)
residual = Q(x) = x - U(low)
```

该设计必须满足：

```text
x = U(low) + residual
D(residual) = 0
max absolute error < 1e-6
```

相比 trilinear 模糊分解，这是严格的幂等投影；未来 residual diffusion 的噪声、网络输出和每个
采样步都将重新投影到 `Q` 子空间，因此第二阶段在数学上不能改写第一阶段决定的 `4³` 块均值和
低频脑形。residual 只做 train-only RMS scale，不减均值，避免破坏 `D(residual)=0`。

### 40.3 新的 anatomy condition 合同

Step16C 禁止复用旧 foreground。新条件名为 `anatomical_support`，明确不是人工脑分割：

```text
finite = isfinite(image)
nonzero = image[finite AND image != 0]
dynamic_range = max(image[finite]) - min(image[finite])
对 nonzero 在完整 finite dynamic range 上建立固定4096-bin直方图
background_level = 计数最多 bin 内非零值的 median
nonzero_tolerance = max(1e-8, 1e-8 × dynamic_range)
candidate = finite AND abs(image) > nonzero_tolerance
            AND image > background_level + 0.01 × dynamic_range
support = candidate UNION lesion
```

禁止用 `np.unique/argmax` 估计浮点精确众数。正式 numeric audit 覆盖66例 train/validation，人工
montage 只展示 train；16例 test 不进入 payload、逐病例统计或视觉审计。预注册 support 占比范围为
`[0.10, 0.50]`，并要求病灶100%包含、图像/掩膜含 qfac 的 geometry 一致、条件通道非近常数。

64³和16³均使用三个连续/二值条件通道：

```text
lesion_fraction
lesion_presence
anatomical_support_fraction
```

这样既保留小病灶是否存在，又保留高负荷病灶的真实体积分数，避免单独 max-pool 扩大病灶。

### 40.4 已完成的独立代码

新目录：

```text
code/ultra/16c_multiscale_latent_diffusion/
```

当前 Phase A 文件：

```text
scripts/common.py
scripts/build_multiscale_dataset.py
scripts/audit_multiscale_dataset.py
scripts/audit_decomposition_scale.py
scripts/record_manual_gate.py
scripts/record_scale_gate.py
run_build_dataset.sh
run_audit_dataset.sh
run_record_support_gate.sh
run_scale_audit.sh
run_record_scale_gate.sh
```

canonical 源 split 固定56/10/16，但 Phase A payload 仅物化56 train+10 validation；16 test 只保存
locked subject IDs。独立审计复核 active/source index、两个 payload 的严格 schema、固定 latent、
Autoencoder、decoder实现与split SHA256、66例源NIfTI逐文件SHA256、含qfac的geometry、train-only
normalization、精确代数和5-fold OOF映射。numeric、support manual、scale summary/metrics/三montage
均用SHA256闭环，未知字段或错配文件不能通过。

本地已确认 `python`、torch 2.8.0+cu129 可运行。2026-07-23 最终66例版本真实
build+independent audit PASS：`flags=[]`，split=56/10，low重算误差0，重建误差
`4.76837158e-07`，`D(residual)`最大误差`3.50177288e-07`，64³/16³条件重算误差均为0；support
占比 min/median/max=`0.182775/0.247767/0.335104`。Python `py_compile` 和 Git Bash `bash -n` PASS。

本地train-only support montage预检通过；FP32/no-AMP确定性尺度审计显示 low16 保留全局脑轮廓，
low16/low32全局MAE均值分别为`0.097068/0.049638`，gradient ratio分别为`0.4416/0.6587`。
在尚未查看任何diffusion结果前，本地预检选择 factor-4/low16；服务器正式结果仍必须重跑并返回。

### 40.5 当前严格停止点

服务器当前严格顺序为：dataset build → independent numeric audit → 返回 `audit_summary.json`、
`audit_report.md`、`independent_case_audit.csv` 和 train-only montage → provenance-bound support gate →
FP32/no-AMP scale audit → 返回 metrics 与三张montage → provenance-bound scale gate。只有服务器
`selected_low_size=16` 正式冻结后，才允许实现/启动 Stage 1 low diffusion。

若 low16 不合格，当前 factor-4 schema 必须判定 FAIL 并另建32³数据合同；不能在同一 payload 中直接
把尺度改成32。当前仓库尚未开放 Stage 1 diffusion 训练脚本，因此现在不得运行 Step16B 或自行训练。

### 40.6 2026-07-23 服务器正式 Phase A numeric/support 审计 PASS

服务器正式构建结果已下载到：

```text
code/ultra/16c_multiscale_latent_diffusion/audit/dataset_contract/
```

独立复核结果：

```text
status                                  = NUMERIC_PASS_REQUIRES_VISUAL_REVIEW
flags                                   = []
split                                   = 56 train / 10 validation
test physically excluded               = true
low recompute max abs                   = 0
exact reconstruction max abs            = 4.76837158203125e-07
D(residual) max abs                     = 3.501772880554199e-07
condition64 / condition16 recompute     = 0 / 0
support fraction min / median / max     = 0.182775 / 0.247767 / 0.335104
OOF fold counts                         = 11 / 11 / 11 / 11 / 12
case rows / flagged rows                = 66 / 0
```

正式身份：

```text
dataset SHA256        = E229144749F57221FE5ED7A1D5FF8D64E0190258249FF528E4D68E194CBEC71A
conditions SHA256     = FE4830428AE5BBE245C8D2FEAC420E2CF1E0A21900394AD4FCB0C3E353418343
source manifest SHA   = 60A859E2ECF617886E4AD0BC162F9121ABFB43571EBAE3F1055E20D04336437E
support montage SHA   = 4AE68A87D7D9EE456E7E1319F072FF4C372A7427DF2A8AD168CD28DBD2ACD9AB
```

Codex 已检查 train-only 六例分层 montage（309、214、348、444、456、173）：support 覆盖有效脑组织，
主体黑背景被排除，病灶均包含；少量扫描边缘条带来自源图像支持区域，不属于旧 foreground 近全1失效。
因此正式 `support_visual` 判定为 PASS。下一步只允许记录 provenance-bound support gate，然后运行
FP32/no-AMP deterministic scale audit；在尺度 gate 前仍不得启动 diffusion。

### 40.7 2026-07-23 服务器正式 deterministic scale audit PASS：冻结 low16

正式 scale audit 满足运行合同：仅6例 train（144、370、323、303、456、305），FP32、AMP关闭、
seed=`20260723`，服务器环境为 PyTorch 2.7.1+cu118、CUDA 11.8、RTX 2080 Ti。dataset、numeric
audit、support gate、Autoencoder、decoder实现和latent哈希全部匹配。

配对结果（参考为同一病例完整 mu 经冻结 decoder）：

| 指标 | low16 | low32 | low32相对low16 |
|---|---:|---:|---:|
| global MAE mean | 0.097078 | 0.049649 | 降低48.86% |
| support MAE mean | 0.235397 | 0.122729 | 降低47.86% |
| support-boundary MAE mean | 0.270917 | 0.151596 | 降低44.04% |
| gradient ratio to full | 0.441526 | 0.658641 | 增加0.217115 |

三视图人工复核显示：low16 虽然按设计呈现明显块状和平滑，但6/6病例均保留完整脑外轮廓、左右布局、
主要低频灰度结构及粗略脑室位置，满足 Stage 1 只负责“全局脑形”的预注册职责。它不是最终生成图；
内部解剖、边界锐度和纹理由严格 `Q` residual 恢复。真实 `low16 + residual` 具有已验证的精确重建恒等式。

low32 的确定性重建更好，但当前 factor-4 payload 没有 low32 target/condition32/factor-2 residual，且
32³会令 Stage 1 空间自由度比16³增加8倍。在看到任何 diffusion 结果前，正式决定保留当前合同并冻结：

```text
decomposition_scale_visual = PASS
selected_low_size          = 16
```

正式证据哈希：

```text
scale summary   = BBDA330EA62511554772CE54CD070D14FEF039B0B63F5B6227F3FF9AA731D0CF
scale metrics   = 596B58686A81C7CA9C26A76E6B1C0D310C8E452BA0E984740B24EDA2D61F4B53
sagittal        = 4C8C2548F413D527FA1579877AAAACB00F8445F99561491B038E15C5536B2E7D
coronal         = 73A4C9FAAB86CC393CA4C63BC7FDD72B1861F3DAA653EAD26D5919FBD8C99560
axial           = D5778D0F1F8F01A883376FF5838AAF2681A5D949D97ACFE0B989CEEEB8EE0505
```

下一步只允许记录 provenance-bound `SCALE_VISUAL_GATE.json`。记录成功后 Phase A 才完整闭环，随后
实现全新的 Step16C Stage 1 low16 diffusion；不得复用 Step16B 权重，也不得生成 test。

### 40.8 2026-07-23 正式 SCALE_VISUAL_GATE 已记录，Phase A 完整闭环

用户返回的服务器终端截图确认正式文件已成功生成：

```text
gate              = decomposition_scale_visual
status            = PASS
selected_low_size = 16
reviewer          = jackey+Codex
manual_decision   = true
```

该 gate 同时绑定当前 dataset、numeric audit、support visual gate、scale summary/metrics、三张 scale montage、冻结 Autoencoder、latent 和 decoder implementation 的 SHA256。截图中的正式身份与第40.6–40.7节完全一致，因此 Step16C Phase A 现已完整结束，不再存在数据、support 或 decomposition scale 的待办项。

从这一刻起，`low16` 是在任何 diffusion 结果出现前冻结的预注册尺度。后续不得因生成结果好坏切换到 low32；如 Stage 1 失败，应分析训练/条件/模型原因或判定路线失败，而不能事后改变 Phase A 尺度合同。

## 41. 2026-07-23 Step16C Stage 1 low16 diffusion 已完成代码预注册

### 41.1 已实现文件

```text
code/ultra/16c_multiscale_latent_diffusion/scripts/stage1_common.py
code/ultra/16c_multiscale_latent_diffusion/scripts/train_stage1_low16.py
code/ultra/16c_multiscale_latent_diffusion/scripts/sample_stage1_low16.py
code/ultra/16c_multiscale_latent_diffusion/scripts/audit_stage1_low16.py
code/ultra/16c_multiscale_latent_diffusion/scripts/record_stage1_gate.py
code/ultra/16c_multiscale_latent_diffusion/scripts/promote_stage1_low16.py

code/ultra/16c_multiscale_latent_diffusion/run_stage1_smoke.sh
code/ultra/16c_multiscale_latent_diffusion/run_stage1_train.sh
code/ultra/16c_multiscale_latent_diffusion/run_stage1_sample_val.sh
code/ultra/16c_multiscale_latent_diffusion/run_stage1_audit_val.sh
code/ultra/16c_multiscale_latent_diffusion/run_stage1_record_gate.sh
code/ultra/16c_multiscale_latent_diffusion/run_stage1_promote_two_seeds.sh
code/ultra/16c_multiscale_latent_diffusion/STAGE1_README_ZH.md
```

### 41.2 冻结的 Stage 1 科学合同

```text
target          = low_targets，2×16³
condition       = conditions_16，3×16³
condition order = lesion_fraction / lesion_presence / anatomical_support_fraction
split           = 56 train / 10 validation
test            = 物理隔离
normalization   = payload 中56 train-only low mean/std
initialization  = fresh random；无 Step16B 权重入口
diffusion       = cosine VP schedule + v-prediction
network         = 3D conditional U-Net + 4³ bottleneck attention
selection       = EMA fixed multi-noise validation weighted v-MSE
```

训练前、断点恢复、采样和审计都会重新验证完整 Phase A SHA256 证据链。checkpoint 采用 fsync + atomic replace；resume 强制核对 dataset/gate/code/model/schedule/hyperparameter/split/normalization，并恢复 Python、NumPy、CPU/CUDA 和 DataLoader RNG。train-only augmentation 仅使用同步左右翻转；classifier-free full-condition dropout 和 lesion-only dropout 预先固定。

### 41.3 生成质量门禁

训练结束状态只能是：

```text
TRAINING_COMPLETE_REQUIRES_GENERATION_GATE
```

正式采样冻结为全部10 validation、每例4个固定 seed、DDIM100、guidance 1.5、FP32/no-AMP。相同初始噪声还会生成 lesion-null 反事实。独立审计覆盖 latent manifold、训练样本近复制、跨 seed 多样性、条件局部响应、冻结 decoder 下的 low-only 脑形与 support 对齐，并明确禁止把随机生成样本与相应真实病例计算逐病例 MAE/PSNR/SSIM。

每个训练 seed 只有在 numeric audit 返回：

```text
NUMERIC_PASS_REQUIRES_STAGE1_VISUAL_REVIEW
```

且10例三视图人工复核通过后，才允许生成该 seed 的 `STAGE1_VISUAL_GATE.json`。正式要求两个独立训练 seed（预注册为 `20260724` 和 `20260725`）均 PASS；随后只允许写入 `STAGE1_TWO_SEED_PROMOTION.json` 并进入5-fold train-only cross-fitting/OOF low。当前没有实现 Stage 2，也没有授权 test 或 Step18。

### 41.4 代码验证状态

- 6个新增 Python 文件 `py_compile` PASS；
- 6个新增 Bash wrapper `bash -n` PASS；
- Stage1Low16UNet CPU 前向输出严格为 `B×2×16×16×16`；
- cosine schedule 首末累计 alpha、v-prediction 张量形状和最小模型前向均通过；
- 正式服务器运行顺序和完整命令见 `STAGE1_README_ZH.md`。

### 41.5 2026-07-23 Stage 1 服务器 smoke 完整 PASS

服务器正式 Phase A 证据链下已完成：

```text
run = step16c_stage1_smoke_20260723
epochs = 2
train batches per epoch = 2
optimizer updates total = 4
model = Stage1Low16UNet(base=8, time_dim=64, attention_heads=4)
target / condition = 2×16³ / 3×16³
initialization = fresh_random_no_step16b_weights
```

训练与固定 validation 结果：

| epoch | train weighted v-MSE | fixed val weighted v-MSE | fixed val unweighted v-MSE |
|---:|---:|---:|---:|
| 1 | 1.1514375 | 1.1416149 | 0.9325526 |
| 2 | 1.1359469 | 1.1415647 | 0.9325250 |

epoch 2 相对 epoch 1 的 fixed validation 改善约 `5.02e-5`，超过预注册 `min_delta=1e-5`，因此 `best_epoch=2`、`stale_evaluations=0`。这仅证明训练链路可工作；4次更新的 loss 变化不用于判断模型收敛或生成质量。

checkpoint 完整性：

```text
latest epoch                  = 2
best checkpoint epoch         = 2
latest/best model state equal = true
latest/best EMA state equal   = true
latest SHA256                 = 5480BD7BB10B7986094173A2B483F87FA9F80BCB9E015AE38726923E56E3CCF3
best SHA256                   = 5480BD7BB10B7986094173A2B483F87FA9F80BCB9E015AE38726923E56E3CCF3
model/EMA state keys          = 134 / 134
```

`latest.pt` 同时包含 optimizer、cosine LR scheduler、AMP scaler、Python/NumPy/torch CPU/单GPU CUDA/DataLoader generator RNG，满足精确 resume 所需状态。epoch 1/2 周期 checkpoint、atomic `latest.pt`、validation-selected `best.pt`、history、summary 和 run contract 均存在。

身份链复核：

```text
dataset SHA256             = E229144749F57221FE5ED7A1D5FF8D64E0190258249FF528E4D68E194CBEC71A
scale visual gate SHA256   = 3E87C82D9D0B96B810BCE76B569AE37F6D04CB830AF074397F4D4C8133CF1A7B
stage1_common SHA256       = 70F8531ECCF5F5A17840DE13DB6CC00835F5B5D58F3A7A7A775168794C258B71
train_stage1 SHA256        = 373B749FF5C766D7CF39298930EF6B9112AAF1C3D0CB13143C0CC63D2175562F
test_used                  = false
```

服务器 checkpoint 中的两个实现哈希与当前本地待上传代码逐字节一致，因此不存在“smoke 用旧代码、正式训练用新代码”的漂移。正式状态为：

```text
TRAINING_COMPLETE_REQUIRES_GENERATION_GATE
```

判定：**工程与科学合同 smoke PASS，可以启动第一个正式训练 seed 20260724。** smoke checkpoint 不得用于正式采样、人工门禁或 Step18；正式训练仍必须使用 `base_channels=48`、完整56例、`validation_repeats=4` 和预注册配置。

### 41.6 2026-07-23 第一个正式 Stage 1 seed 训练完成：冻结 epoch 450 候选

正式运行：

```text
run                    = step16c_stage1_low16_seed20260724
training seed          = 20260724
model                  = Stage1Low16UNet，base_channels=48
parameters             = 9,644,066
batch / accumulation   = 8 / 1
train cases            = 56（每epoch 7 updates）
validation             = 全10例 × 4固定噪声重复
selection              = EMA fixed weighted v-MSE
test_used              = false
```

服务器终端显示训练到 epoch 760 后触发预注册 early stopping；validation 共执行77次。主要轨迹：

| epoch | train weighted v-MSE | fixed val weighted v-MSE | fixed val unweighted v-MSE |
|---:|---:|---:|---:|
| 1 | 0.9288680 | 1.1564788 | 1.0002936 |
| 100 | 0.2114886 | 0.6149365 | 0.5534145 |
| 200 | 0.1614985 | 0.3120294 | 0.2671342 |
| 300 | 0.1380982 | 0.1904317 | 0.1479325 |
| 400 | 0.1004427 | 0.1565131 | 0.1118210 |
| **450** | **0.0946360** | **0.1541474** | **0.1072483** |
| 500 | 0.0852776 | 0.1568458 | 0.1069989 |
| 600 | 0.0804554 | 0.1685142 | 0.1120315 |
| 700 | 0.0975486 | 0.1844284 | 0.1207531 |
| 760 | 0.1019305 | 0.1945737 | 0.1264188 |

预注册的 weighted validation 指标在 epoch 450 达到最优，之后持续恶化；训练 loss 仍处于更低水平，属于明确的 train/validation 泛化间隙，而不是继续训练的理由。epoch 460–480 的 unweighted 指标虽有约 `5e-4` 的进一步下降，但 checkpoint selection 事前冻结为 weighted 指标，不允许事后换指标。因此正式候选必须是 `best.pt` 的 epoch 450，禁止使用 epoch 750/760 或 `latest.pt`。

正式 best checkpoint 复核：

```text
checkpoint epoch       = 450
best weighted val      = 0.15414741914719343
best checkpoint SHA256 = C2EB3EB1C1E4DB34900E949FD257CD8C9C5415DE5E4C1F8FC33E49F3A925BC89
model finite           = true
EMA finite             = true
model/EMA different    = 134/134 state keys
optimizer states       = 134
forward output         = 1×2×16×16×16，finite
```

checkpoint 可完整加载，EMA 前向均值/标准差约为 `0.03263/1.00534`，没有 NaN/Inf、截断或错误架构。Phase A、dataset、split、normalization、Autoencoder、latent、scale gate 和训练实现哈希仍与 smoke/预注册完全一致。判定仅为：

```text
TRAINING_COMPLETE_REQUIRES_GENERATION_GATE
```

它是合法的第一个 Stage 1 生成候选，但尚未证明生成质量。

本地下载快照存在归档不一致：服务器截图显示 epoch 760 正常结束，但本地 `history` 到760、`summary/latest` 到750，且本地周期文件 `epoch_0500.pt` 为0字节。这说明部分服务器文件下载/同步不完整，不代表训练失败；正式 `best.pt` 是 epoch450、大小正常、SHA和加载/前向均通过，因此不受影响。后续正式采样应直接在服务器使用服务器端 `best.pt`；本地零字节周期 checkpoint 不得用于任何分析。

训练终端还显示 cuBLAS、`max_pool3d` backward 和 memory-efficient attention backward 的 nondeterministic warning。程序的 seed、RNG 和断点状态均已保存，但因为 `torch.use_deterministic_algorithms(..., warn_only=True)` 允许这些算子继续运行，不能声称跨重启/跨GPU bitwise identical；这不破坏当前 checkpoint 的统计训练有效性，也不构成数据泄漏。正式研究依赖两个独立训练 seed 和完整生成 gate，而不是单次 bitwise replay。后续所有正式 FP32 validation 采样应设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，减少前向 cuBLAS 非确定性；第二训练 seed 保持与第一 seed 相同的训练协议，避免中途改变实验条件。

### 41.7 2026-07-23 seed 20260724 正式 validation 采样完成：latent 预检通过

正式采样身份：

```text
checkpoint epoch / SHA256 = 450 / C2EB3EB1C1E4DB34900E949FD257CD8C9C5415DE5E4C1F8FC33E49F3A925BC89
subjects                  = 014,101,109,178,234,290,336,373,440,447
samples per subject       = 4
sampling seeds            = 20260731,20260732,20260733,20260734
sampler                   = deterministic DDIM v-prediction, eta=0
steps / guidance          = 100 / 1.5
precision                 = FP32/no-AMP
test_used                 = false
sample payload SHA256     = 005982C87BD3F14352379250B9E41A0790DDCE16F8917FED67A69D4FBF0BEABB
```

payload 严格包含：

```text
generated_low_normalized  = 10×4×2×16³
generated_low             = 10×4×2×16³
lesion_null counterparts  = 10×4×2×16³
conditions_16             = 10×3×16³
```

病例顺序、dataset/scale gate/checkpoint/采样实现哈希全部匹配；反归一化最大误差和 condition 重算最大误差均为0，全部张量有限。随机样本仍明确标记为不能与对应真实 validation 病例计算 paired target error。

不依赖 decoder 的只读预检：

```text
generated normalized channel mean = [ 0.002184, -0.041916 ]
generated normalized channel std  = [ 1.023139,  0.928344 ]
generated range                   = [-2.471452, 4.847376]

real validation NN-to-train median/max = 0.465447 / 0.609598
generated NN-to-train min/median/max   = 0.385157 / 0.444585 / 0.573118
registered manifold limit              = 0.914397
fraction within manifold limit         = 1.000000
memorization floor / observed minimum  = 0.009309 / 0.385157

train pairwise median                  = 0.708988
within-condition 4-seed median         = 0.178178
registered diversity interval          = [0.035449, 1.410578]
identical seed pairs                    = 0

lesion/null response ratio median      = 2.122484
fraction response ratio > 1            = 1.000000
minimum response ratio                 = 1.067830
```

因此所有无需解码的预注册检查均预期 PASS：样本没有离开真实 low latent 流形，没有训练样本近复制，没有四seed坍缩或方差爆炸，并且模型没有完全忽略 lesion condition。个别低非病灶差异病例的 response ratio 很高，可能来自分母接近0；正式结论必须结合独立 CSV、decoder support 指标和三视图，不能单独把高 ratio 解释为更好的病灶真实性。

当前状态仍为：

```text
VALIDATION_SAMPLES_REQUIRE_INDEPENDENT_AUDIT
```

尚未检查冻结 decoder 后的全局脑轮廓、support 对齐、空脑/团块伪影和四seed可视多样性，因此不得记录 Stage 1 PASS，也不得启动第二训练 seed。下一步只允许运行正式 `run_stage1_audit_val.sh`，生成 numeric summary、两个 CSV 和三张10病例 montage。

### 41.8 2026-07-23 seed 20260724 独立 Stage 1 audit 完成：numeric PASS，视觉复核建议 PASS

正式审计输出：

```text
status = NUMERIC_PASS_REQUIRES_STAGE1_VISUAL_REVIEW
flags = []
test_used = false
random generated-to-real paired MAE = false
```

全部预注册数值检查通过：

```text
manifold fraction within limit                 = 1.000000
generated support MAE median                   = 0.326719
registered support MAE limit                   = 0.598434
generated support soft Dice median             = 0.582806
own-condition support MAE < shifted MAE        = true
lesion localized response                      = true
lesion response majority                       = true
within-condition diversity not collapsed      = true
within-condition diversity not explosive       = true
no near training copy                          = true
```

三视图 montage 的人工复核（10例、每例4个 seed）结论：

1. 所有病例均保留了可辨认的脑外轮廓、左右布局和主要低频脑结构；
2. 未观察到空脑、明显脑外大面积泄漏、单个异常巨型团块或四 seed 完全复制；
3. 四 seed 在脑形和内部低频强度上存在受控变化，与 latent diversity 数值一致；
4. 生成图相对于 full-real 明显块状/平滑，这是 low16 合同的预期表现，不应以最终图像质量标准否定 Stage 1；内部解剖边界、病灶纹理和锐度仍必须由未来 `Q` residual 阶段恢复；
5. support 对齐数值虽通过，但 Dice 中位数约 `0.583`、own-vs-shifted MAE 优势有限，因此这里只确认“达到 Stage 1 全局脑形门槛”，不声称条件控制已完美。

基于 numeric flags 为空且三视图满足 Stage 1 预注册职责，Codex 的人工决定为：

```text
推荐记录 step16c_stage1_low16_visual = PASS
```

这仍需由用户在服务器执行 provenance-bound `run_stage1_record_gate.sh` 写入正式 `STAGE1_VISUAL_GATE.json`；在该 JSON 生成前，程序状态仍必须保留为 `NUMERIC_PASS_REQUIRES_STAGE1_VISUAL_REVIEW`。该 PASS 只冻结训练 seed `20260724`，不授权 Stage 2、test 或 Step18。

### 41.9 2026-07-23 seed 20260724 正式 Stage 1 visual gate PASS

服务器已生成并复核：

```text
gate          = step16c_stage1_low16_visual
status        = PASS
training_seed = 20260724
reviewer      = jackey+Codex
manual_decision = true
test_used     = false
```

正式 gate 绑定的 checkpoint SHA256 为：

```text
C2EB3EB1C1E4DB34900E949FD257CD8C9C5415DE5E4C1F8FC33E49F3A925BC89
```

因此 Step16C Stage 1 已完成一个独立训练 seed 的完整闭环：训练 → validation 采样 → latent/condition/manifold/diversity audit → decoder support audit → 三视图人工复核 → provenance-bound PASS。该 gate 的解释明确限定为“只对 seed 20260724 有效”，不授权 Stage 2、test 或 Step18。

## 42. 当前科研进度、瓶颈与剩余风险

### 42.1 已完成的研究阶段

| 阶段 | 状态 | 当前结论 |
|---|---|---|
| Step14D Autoencoder | 完成并冻结 | c2-s64 reconstruction、test、robustness 通过；decoder 身份和实现哈希冻结 |
| Step16B diffusion | 正式 FAIL | 旧 foreground 条件近常数、2×64³ 联合分布失败；权重和样本弃用 |
| Step16C Phase A | 完成并冻结 | numeric/support/scale 全部 PASS，正式选择 low16 |
| Stage 1 seed 20260724 | PASS | low16 全局脑形、latent manifold、条件响应、support 和视觉 gate 通过 |
| Stage 1 seed 20260725 | PASS | 训练、采样、numeric audit、三视图复核与 provenance-bound gate 全部通过 |
| Stage 1 双种子晋级 | PASS | 两个独立 seed、不同 checkpoint、相同冻结合同，正式授权5-fold train-only OOF low |
| 5-fold train-only OOF low | fold0–1完成，进度2/5 | 两折合同、训练轨迹、checkpoint与零泄漏字段通过；待fold2–4 |
| Stage 2 residual diffusion | 未开始 | 不能提前实现或训练 |
| final test / Step18 | 未授权 | 必须等 Stage 2 完整 gate 和最后一次 test |

### 42.2 当前第一瓶颈：只有一个独立 seed

目前最直接的科学瓶颈不是代码，而是独立重复性。seed 20260724 已通过，但单个 seed 不能证明 Stage 1 的结果不依赖初始化偶然性。必须用相同训练协议完成 `20260725`，再分别采样、审计和人工复核；两个 gate 都 PASS 后才能写入双种子晋级记录。

### 42.3 当前第二瓶颈：low16 只负责全局脑形，不负责最终图像细节

当前生成图表现出的块状、平滑和内部解剖细节不足是 low16 合同的预期限制，不是 Step14D decoder 再次失败。low16 的自由度被预注册为 Stage 1 的全局结构；真正的边界锐度、病灶纹理、局部解剖和高频细节必须由严格投影到 `Q` 子空间的 residual diffusion 恢复。因此，当前 Stage 1 图像不能直接作为最终 MRI，也不能送入 Step18。

### 42.4 当前第三瓶颈：support 条件通过但控制强度一般

Stage 1 decoded support soft Dice 中位数约 `0.583`，own-condition 相对 shifted-condition 的 MAE 优势存在但不大。它足够通过预注册的“全局脑形/条件响应”门槛，但不能宣称 anatomical support 控制已经完美。第二 seed 和后续 residual/end-to-end gate 必须继续监控这一点；若两个 seed 不能稳定通过，优先分析条件利用、模型容量和 residual 接口，而不是事后修改 low16 尺度或阈值。

### 42.5 当前第四瓶颈：小样本与高维 residual 的泛化风险

有效训练仅56例。Stage 1 目标为 `2×16³`，仍可通过固定 validation 和双 seed 监控；但 Stage 2 residual 是 `2×64³` 且必须满足 `D(residual)=0`，自由度和噪声维度大得多，过拟合、条件忽略和采样漂移风险显著增加。为此必须先做5-fold train-only cross-fitting，得到 OOF low，再按预注册比例构造 Stage 2 条件；不能直接用同一病例的真实 low 作为其生成条件并把结果当作泛化证据。

### 42.6 工程风险：GPU 后端不是 bitwise deterministic

训练日志中的 cuBLAS、`max_pool3d` backward 和 memory-efficient attention warning 说明当前 CUDA 后端允许非确定性算子。RNG、checkpoint 和证据链仍完整，当前 seed 的统计结论有效，但不能声称跨重启或跨 GPU 完全 bitwise identical。正式研究应保持相同 runtime、相同协议、两个独立 seed 和固定采样面板；采样时继续设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。

### 42.7 当前唯一正确的下一步

Stage 1 双种子 promotion 已完成。当前唯一授权的下一步是实现并运行5-fold train-only Stage 1 cross-fitting，为56个训练病例生成严格 out-of-fold low；不得提前开始 Stage 2、test 或 Step18。

### 42.8 2026-07-23 第二个正式 Stage 1 seed 训练完成：可进入独立生成审计

正式运行 `step16c_stage1_low16_seed20260725` 已完成，合同与 seed 20260724 完全一致：

```text
training seed          = 20260725
model                  = Stage1Low16UNet，base_channels=48
parameters             = 9,644,066
train cases            = 56（每epoch 7 updates）
validation             = 全10例 × 4固定噪声重复
initialization         = fresh_random_no_step16b_weights
test_used              = false
```

训练轨迹：

| epoch | train weighted v-MSE | fixed val weighted v-MSE | fixed val unweighted v-MSE |
|---:|---:|---:|---:|
| 1 | 0.9194803 | 1.1561478 | 1.0000759 |
| 100 | 见 history | 约持续下降 | - |
| 300 | - | - | - |
| 400 | - | - | - |
| **490** | - | **0.1515298** | **0.1039522** |
| 790 | 0.0805666 | 0.1847799 | 0.1193099 |

epoch 490 是预注册 weighted validation 指标的最优点，随后持续恶化至 epoch 790，触发 `patience_evaluations=30` early stopping。不得使用 `latest.pt` 或 epoch 790 做正式采样；正式候选为：

```text
best epoch       = 490
best val metric  = 0.15152984205633402
best SHA256       = 18CDA79964B6D3AE47A6C4BBE8BF4097775E98216008C4A3F9D532D50236EE06
latest SHA256     = 9AFB9D1861240FE4EC5AE9BEB524AF9A3B0642E661812357EDCB7E48BA04BE7A
```

正式 best checkpoint 已独立加载复核：model/EMA 参数均有限，EMA 前向输出严格为 `1×2×16×16×16` 且有限，optimizer state 134项，RNG 字段完整。两个 seed 的 `stage1_common.py` 和 `train_stage1_low16.py` SHA256 均为当前冻结版本：

```text
stage1_common = 70F8531ECCF5F5A17840DE13DB6CC00835F5B5D58F3A7A7A775168794C258B71
train_stage1  = 373B749FF5C766D7CF39298930EF6B9112AAF1C3D0CB13143C0CC63D2175562F
```

相对于 seed 20260724 的 best weighted validation `0.1541474`，seed 20260725 的 `0.1515298` 略优，但这不是最终生成质量结论。当前两个 seed 都只有训练候选身份；seed 20260724 已有 visual gate PASS，seed 20260725 尚未采样、审计或视觉 gate。双种子晋级仍未完成。

### 42.9 2026-07-23 seed 20260725 正式 validation 采样完成：完整性 PASS，待独立 audit

正式采样目录：

```text
code/ultra/16c_multiscale_latent_diffusion/samples/step16c_stage1_low16_seed20260725_val_ddim100_g1p5
```

采样严格绑定 epoch 490 的 `best.pt`，未使用 `latest.pt` 或 test：

```text
subjects             = 10例完整 validation（014,101,109,178,234,290,336,373,440,447）
samples per subject  = 4
sample count         = 40
sample seeds         = 20260731,20260732,20260733,20260734
sampler              = deterministic DDIM v-prediction, eta=0
DDIM steps           = 100
guidance scale       = 1.5
precision            = fp32
checkpoint SHA256    = 18CDA79964B6D3AE47A6C4BBE8BF4097775E98216008C4A3F9D532D50236EE06
sample payload SHA256= 87987CF9D5733286377A9B60B86BB8FF80A3E03C44C1A3A556B605668BC8D035
test_used            = false
```

对 `stage1_validation_samples.pt` 的独立只读结构与数值复核结果：

| 张量 | 形状 | 数值范围 | NaN/Inf |
|---|---|---:|---:|
| `generated_low_normalized` | `10x4x2x16x16x16` | `[-2.47468, 5.07615]` | `0/0` |
| `generated_low` | `10x4x2x16x16x16` | `[-1.97488, 4.27782]` | `0/0` |
| `lesion_null_low_normalized` | `10x4x2x16x16x16` | `[-2.51285, 4.93948]` | `0/0` |
| `lesion_null_low` | `10x4x2x16x16x16` | `[-2.00534, 4.16265]` | `0/0` |
| `conditions_16` | `10x3x16x16x16` | `[0, 1]` | `0/0` |

40个生成样本均精确唯一。相同受试者四个采样种子的两两 RMSE 中位数为 `0.14108`（seed 20260724 对照为 `0.14636`），最小值为 `0.12604`；跨种子平均体素方差为 `0.008301`（对照为 `0.008943`）。生成与 lesion-null 条件的 RMSE 中位数为 `0.03989`（对照为 `0.04183`）。这些结果未显示明显精确重复、采样塌缩或病灶条件完全失效，且总体尺度与首个 PASS seed 接近。

这里的结论仅为“采样 payload 完整性与基础数值检查 PASS”。它不能替代正式 manifold/diversity/condition/decoder-support audit，也不能提前写入视觉 PASS。下一步必须运行 `run_stage1_audit_val.sh`；只有 numeric audit 无 flag 且10例三视图人工复核通过，才能为 seed 20260725 写入 `STAGE1_VISUAL_GATE.json`。双种子晋级、OOF、Stage 2、test 和 Step18 当前仍未授权。

### 42.10 2026-07-23 seed 20260725 正式 audit 与人工三视图复核 PASS

正式 evaluation 目录：

```text
code/ultra/16c_multiscale_latent_diffusion/evaluation/step16c_stage1_low16_seed20260725_val_gate
```

`stage1_audit_summary.json` 状态为 `NUMERIC_PASS_REQUIRES_STAGE1_VISUAL_REVIEW`，`flags=[]`，全部13项冻结检查为 true。provenance 与训练和采样阶段完全一致：

```text
checkpoint SHA256 = 18CDA79964B6D3AE47A6C4BBE8BF4097775E98216008C4A3F9D532D50236EE06
sample SHA256     = 87987CF9D5733286377A9B60B86BB8FF80A3E03C44C1A3A556B605668BC8D035
audit SHA256      = B378DBD5F9625D70A58DDD22CC4A21205C2BA78384E9154B40C2CD71AF29F290
split             = validation_only
test_used         = false
paired target MAE = 未计算（符合随机生成审计合同）
```

核心冻结指标及与第一个 PASS seed 的对照：

| 指标 | seed 20260724 | seed 20260725 | 结论 |
|---|---:|---:|---|
| generated NN-to-train median | 0.44458 | 0.44785 | 流形距离稳定，无近复制 |
| manifold fraction | 1.000 | 1.000 | PASS |
| within-condition diversity median | 0.17818 | 0.17170 | 多样性稳定，无塌缩/爆炸 |
| lesion/nonlesion response ratio median | 2.12248 | 2.22637 | 条件响应明确 |
| ratio > 1 fraction | 1.000 | 0.900 | 多数样本局部响应，PASS |
| generated support MAE median | 0.32672 | 0.33122 | 接近首个 seed，低于冻结上限 |
| generated support soft Dice median | 0.58281 | 0.57334 | 略低但稳定复现 |
| shifted support MAE mean | 0.34018 | 0.33366 | own-condition 优势检查 PASS |

三张 montage（sagittal/coronal/axial）已逐例人工复核。10/10 validation 病例的四个采样均保留连续的全局脑轮廓、合理左右/前后布局与主要低频结构；未见空脑、整体断裂、大块脑外高亮、条纹伪影或跨种子完全复制。四个采样种子存在适度变化。可见的体素块状、边界平滑和脑沟细节缺失符合预注册的 low16 Stage 1 职责，应由后续 Q residual Stage 2 恢复，不能用作本阶段拒绝理由，也不能把这些图宣称为最终 MRI。

因此人工结论为：seed `20260725` 的 Stage 1 low16 visual review **PASS**。但截至本节记录时，服务器尚未生成正式 `STAGE1_VISUAL_GATE.json`，所以双种子晋级仍未在机器可验证证据链中完成。下一步必须先运行 `run_stage1_record_gate.sh`，复核 gate 后再运行 `run_stage1_promote_two_seeds.sh`。promotion 只授权5-fold train-only cross-fitting/OOF low，仍不直接授权 Stage 2、test 或 Step18。

### 42.11 2026-07-23 Stage 1 双种子正式晋级 PASS

seed `20260725` 的正式 `STAGE1_VISUAL_GATE.json` 已生成并逐项重算：

```text
status                  = PASS
manual_decision         = true
training_seed           = 20260725
reviewer                = jackey+Codex
test_used               = false
gate SHA256             = 196F289AC3650E5B8DD1F3734B16E407A3F093EC946D80D90AB493A32ECFF0AD
checkpoint hash match   = true
sample hash match       = true
audit hash match        = true
3 montage hash matches  = true
```

两个正式 gate 的条件同时满足：均为人工 `PASS`，训练 seed 分别为 `20260724`、`20260725`，checkpoint SHA256 不同，Phase A 冻结哈希完全一致，且均未使用 test。项目原始 `promote_stage1_low16.py` 已从仓库根生成规范化 promotion 记录：

```text
file   = code/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE1_TWO_SEED_PROMOTION.json
status = PASS
SHA256 = D5FE3F6C1DB2ACC02CBFC4BF9791633EF8D121E489F1B606096FB5FC262B2C45
seeds  = 20260724,20260725
```

promotion 内两个 gate 路径均为仓库根相对路径，重算哈希全部匹配。其授权边界为：

```text
next_authorized_stage = five_fold_train_only_stage1_cross_fitting_for_oof_low
stage2_authorized     = false
test_access_authorized= false
test_used             = false
```

因此 Stage 1 low16 已完成两次独立训练、固定 validation 采样、numeric/decoder/support/condition audit、人工三视图复核与机器可验证双种子晋级。下一步只能进行5-fold train-only cross-fitting 并为56个训练病例导出 OOF low；当前仍不能训练 Stage 2，不能访问16例 test，也不能将候选样本送入 Step18。

### 42.12 2026-07-23 五折 train-only cross-fitting / OOF low 代码完成

Stage 1 双种子 promotion 后唯一获授权的 OOF 阶段已完整实现，未修改任何已冻结的正式 Stage 1 文件。新增：

```text
scripts/crossfit_common.py
scripts/train_stage1_crossfit.py
scripts/export_stage1_oof.py
scripts/audit_stage1_oof.py
scripts/record_stage1_oof_gate.py
run_stage1_crossfit_fold.sh
run_stage1_export_oof.sh
run_stage1_audit_oof.sh
run_stage1_record_oof_gate.sh
OOF_README_ZH.md
```

科学合同冻结为：

```text
folds                         = 5
held-out counts               = 11 / 11 / 11 / 11 / 12
fit counts                    = 45 / 45 / 45 / 45 / 44
training seeds                = 20260740..20260744
sampling seeds                = 20260801..20260805
batch size                    = 8
optimizer updates per fold    = 3290
budget derivation             = median(450*7, 490*7)
checkpoint selection          = fixed update budget; no validation/held-out selection
normalization                 = each fold fit subjects only
sampler                       = deterministic DDIM100, CFG1.5, FP32
OOF coverage                  = each of 56 train subjects exactly once
official validation used      = false
test used                     = false
```

使用固定更新数而非 held-out early stopping，是为了避免 OOF 病例通过 checkpoint selection 泄漏。正式10例 validation 也不进入 cross-fit 训练或模型选择，避免 Stage 2 的训练条件间接携带 validation 信息。

OOF payload 同时保存 matched low 和同初始噪声的 lesion-null 反事实；后者只用于条件响应审计。代码明确记录随机生成结果不是对应真实病例的配对预测，不允许用配对 MAE/PSNR/SSIM 宣称生成准确性。

独立 OOF audit 将验证：

- 五折 assignment 和56例恰好一次覆盖；
- held-out subject 不存在于该折 fit subjects；
- fold-only normalization 可逐折精确重算；
- 五个 checkpoint、promotion 与 Phase A 哈希绑定；
- 每折流形覆盖、近复制、总体唯一性和归一化尺度；
- lesion/null 条件响应；
- 冻结 decoder 下全部56例 anatomical support；
- 每折首尾各1例、共10例三视图人工 montage；
- validation/test 均未使用。

只有 audit 返回 `NUMERIC_PASS_REQUIRES_OOF_VISUAL_REVIEW` 且人工三视图 PASS，才能生成 `OOF_VISUAL_GATE.json`。该 gate PASS 后才授权 Stage 2，实现前仍不得访问 test 或 Step18。

验证状态：

```text
5 Python files py_compile             = PASS
4 Bash wrappers bash -n               = PASS
fold counts / fit counts              = PASS
fold-only normalization finite        = PASS
minimal model forward/backward/EMA    = PASS
output shape                          = Bx2x16x16x16
formal local end-to-end smoke         = blocked as designed by missing local SUPPORT_VISUAL_GATE.json
```

本机未伪造缺失的 Phase A gate；服务器具备正式完整证据链后才能运行。完整指令见 `code/ultra/16c_multiscale_latent_diffusion/OOF_README_ZH.md`。当前第一步是只训练 fold 0，并检查其 summary；暂不并行启动后续 fold。

### 42.13 2026-07-24 五折 cross-fitting fold0 正式训练完成并通过复核

服务器运行 `step16c_stage1_crossfit_fold0` 已完成，本地下载后对合同、训练轨迹和 checkpoint 进行独立复核：

```text
stage                              = step16c_stage1_low16_crossfit_v1
formal                             = true
fold                               = 0
training seed                      = 20260740
fit / held-out                     = 45 / 11
completed optimizer updates        = 3290
completed epochs                   = 549
batch size                         = 8
model parameters                   = 9,644,066
held-out used for training         = false
held-out used for selection        = false
official validation used           = false
test used                           = false
```

held-out subjects 为：

```text
015,064,144,214,299,312,346,355,378,435,437
```

fold-only normalization：

```text
low mean = [-0.0014172777, 0.0046663326]
low std  = [0.8382549882, 0.8071312904]
```

训练轨迹与状态完整性：

```text
history rows                       = 549
epoch/update monotonic             = true / true
all losses finite                  = true
first epoch loss                   = 0.9728637
first 20 epoch loss median         = 0.6173263
last 20 epoch loss median          = 0.0985146
last epoch loss                    = 0.0984279
scheduler last_epoch               = 3290
final learning rate                = 1e-5
optimizer state entries            = 134
RNG state                          = Python/NumPy/Torch CPU/Torch CUDA/loader完整
EMA tensors finite                 = true
```

正式 checkpoint：

```text
path   = code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_crossfit_fold0/checkpoints/final.pt
size   = 154,563,517 bytes
SHA256 = 98A2FB1355887B1CE22DFDA898C623839EE1853F4F937CE6D674DD74F57FCF96
```

`latest.pt` 与 `checkpoints/final.pt` 的大小和 SHA256 完全一致。fold0 只能证明该折训练过程完整；生成质量必须等五折均完成后统一 OOF export/audit，当前不能单独采样调参，也不能开始 Stage 2、test 或 Step18。下一步按完全相同的冻结合同训练 fold1，seed 必须为 `20260741`。

### 42.14 2026-07-24 五折 cross-fitting fold1 正式训练完成并通过复核

服务器运行 `step16c_stage1_crossfit_fold1` 已完成。fold1 与fold0的 Stage、模型结构、diffusion配置、Phase A哈希、实现哈希和服务器 promotion SHA256 完全一致，仅 held-out fold 与预注册训练seed不同：

```text
stage                              = step16c_stage1_low16_crossfit_v1
formal                             = true
fold                               = 1
training seed                      = 20260741
fit / held-out                     = 45 / 11
completed optimizer updates        = 3290
completed epochs                   = 549
batch size                         = 8
model parameters                   = 9,644,066
held-out used for training         = false
held-out used for selection        = false
official validation used           = false
test used                           = false
promotion SHA256                   = CB12D3A7F6180CF981BE09C5BA1FE81D448EEB413FF1E6947BC22669223A009E
```

held-out subjects：

```text
062,070,071,074,286,370,379,433,446,453,454
```

fold-only normalization：

```text
low mean = [-0.0005427316, -0.0016055824]
low std  = [0.8468158245, 0.7948580980]
```

训练轨迹与状态完整性：

```text
history rows                       = 549
epoch/update monotonic             = true / true
all losses finite                  = true
first epoch loss                   = 0.9980871
first 20 epoch loss median         = 0.6291742
last 20 epoch loss median          = 0.0956912
last epoch loss                    = 0.0753308
scheduler last_epoch               = 3290
final learning rate                = 1e-5
optimizer state entries            = 134
RNG state                          = Python/NumPy/Torch CPU/Torch CUDA/loader完整
EMA tensors finite                 = true
```

正式 checkpoint：

```text
path   = code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_crossfit_fold1/checkpoints/final.pt
size   = 154,563,453 bytes
SHA256 = F6DE98D0A5697D72ACFE89CD16C41D0590BEC25E3300836C33697330E4E54A9F
```

`latest.pt` 与 `checkpoints/final.pt` 完全一致。fold1 正式接受，五折进度为2/5；仍需完成fold2–4后统一导出56例OOF low并做独立audit。当前不得单折调 sampler，不得开始 Stage 2、test 或 Step18。下一步训练fold2，预注册seed为 `20260742`。

### 42.15 2026-07-24 五折 cross-fitting fold2 正式训练完成并通过复核

服务器运行 `step16c_stage1_crossfit_fold2` 已完成。本地下载后对运行合同、训练轨迹、checkpoint 外部哈希及内部状态做了独立复核。fold2 与 fold0/fold1 的 Stage、模型结构、diffusion 配置、Phase A 哈希、实现哈希和服务器 promotion SHA256 完全一致，仅 held-out fold 与预注册训练 seed 不同：

```text
stage                              = step16c_stage1_low16_crossfit_v1
formal                             = true
fold                               = 2
training seed                      = 20260742
fit / held-out                     = 45 / 11
completed optimizer updates        = 3290
completed epochs                   = 549
batch size                         = 8
model parameters                   = 9,644,066
held-out used for training         = false
held-out used for selection        = false
official validation used           = false
test used                           = false
promotion SHA256                   = CB12D3A7F6180CF981BE09C5BA1FE81D448EEB413FF1E6947BC22669223A009E
```

held-out subjects：

```text
010,028,173,262,309,323,338,348,376,377,438
```

fold-only normalization：

```text
low mean = [-0.0001367505, -0.0006149010]
low std  = [0.8437228203, 0.7953657508]
```

训练轨迹与状态完整性：

```text
history rows                       = 549
epoch/update monotonic             = true / true
all losses finite                  = true
first epoch loss                   = 0.9770638
first 20 epoch loss median         = 0.6359816
last 20 epoch loss median          = 0.1090744
last epoch loss                    = 0.1329951
scheduler last_epoch               = 3290
final learning rate                = 1e-5
model / EMA state entries          = 134 / 134
optimizer state entries            = 134
RNG state                          = Python/NumPy/Torch CPU/Torch CUDA/loader完整
checkpoint float values scanned    = 38,576,398
non-finite checkpoint float values = 0
```

正式 checkpoint：

```text
path   = code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_crossfit_fold2/checkpoints/final.pt
size   = 154,563,453 bytes
SHA256 = 4382EC059E35F54596E4F1BC2E2025DD375C09E01CF17851CABE023885CC5A2B
```

`latest.pt` 与 `checkpoints/final.pt` 的大小和 SHA256 完全一致。fold2 正式接受，五折训练进度为 **3/5**。这仍只证明该折训练合同与状态完整，不构成单折生成质量结论；五折全部完成前不得导出部分 OOF、不得单折调整 sampler、不得开始 Stage 2、不得访问 test 或进入 Step18。下一步训练 fold3，预注册 seed 必须为 `20260743`。

### 42.16 2026-07-24 五折 cross-fitting fold3 正式训练完成并通过复核

服务器运行 `step16c_stage1_crossfit_fold3` 已完成。本地下载后对运行合同、训练轨迹、checkpoint 外部哈希及内部状态做了独立复核。fold0–fold3 的 Stage、模型结构、diffusion 配置、Phase A 哈希、实现哈希和服务器 promotion SHA256 均完全一致，仅 held-out fold 与预注册训练 seed 不同：

```text
stage                              = step16c_stage1_low16_crossfit_v1
formal                             = true
fold                               = 3
training seed                      = 20260743
fit / held-out                     = 45 / 11
completed optimizer updates        = 3290
completed epochs                   = 549
batch size                         = 8
model parameters                   = 9,644,066
held-out used for training         = false
held-out used for selection        = false
official validation used           = false
test used                           = false
promotion SHA256                   = CB12D3A7F6180CF981BE09C5BA1FE81D448EEB413FF1E6947BC22669223A009E
```

held-out subjects：

```text
105,153,197,263,264,303,350,441,444,448,452
```

fold-only normalization：

```text
low mean = [0.0022339518, -0.0064095571]
low std  = [0.8465920091, 0.7841714025]
```

训练轨迹与状态完整性：

```text
history rows                       = 549
epoch/update monotonic             = true / true
all losses finite                  = true
first epoch loss                   = 0.9601536
first 20 epoch loss median         = 0.6593688
last 20 epoch loss median          = 0.0999407
last epoch loss                    = 0.0815425
scheduler last_epoch               = 3290
final learning rate                = 1e-5
model / EMA state entries          = 134 / 134
optimizer state entries            = 134
RNG state                          = Python/NumPy/Torch CPU/Torch CUDA/loader完整
checkpoint float values scanned    = 38,576,398
non-finite checkpoint float values = 0
```

正式 checkpoint：

```text
path   = code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_crossfit_fold3/checkpoints/final.pt
size   = 154,563,453 bytes
SHA256 = 83EF58724DE12985056955EC4839E29A5774CB47E8BB4BA618BBF07E688FD801
```

`latest.pt` 与 `checkpoints/final.pt` 的大小和 SHA256 完全一致。fold3 正式接受，五折训练进度为 **4/5**。这仍不构成单折生成质量结论；在 fold4 完成并通过同等复核之前，不得导出部分 OOF、不得调整 sampler、不得开始 Stage 2、不得访问 test 或进入 Step18。下一步训练最后一折 fold4，预注册 seed 必须为 `20260744`。

### 42.17 2026-07-24 五折 cross-fitting fold4 及五折总体覆盖正式通过

服务器运行 `step16c_stage1_crossfit_fold4` 已完成。本地下载后对运行合同、训练轨迹、checkpoint 外部哈希及内部状态做了独立复核：

```text
stage                              = step16c_stage1_low16_crossfit_v1
formal                             = true
fold                               = 4
training seed                      = 20260744
fit / held-out                     = 44 / 12
completed optimizer updates        = 3290
completed epochs                   = 549
batch size                         = 8
model parameters                   = 9,644,066
held-out used for training         = false
held-out used for selection        = false
official validation used           = false
test used                           = false
promotion SHA256                   = CB12D3A7F6180CF981BE09C5BA1FE81D448EEB413FF1E6947BC22669223A009E
```

held-out subjects：

```text
072,174,305,331,358,359,362,403,405,439,445,456
```

fold-only normalization：

```text
low mean = [-0.0001404965, 0.0040535480]
low std  = [0.8381113410, 0.8085806966]
```

训练轨迹与状态完整性：

```text
history rows                       = 549
epoch/update monotonic             = true / true
all losses finite                  = true
first epoch loss                   = 0.9596795
first 20 epoch loss median         = 0.6415821
last 20 epoch loss median          = 0.1093597
last epoch loss                    = 0.1048185
scheduler last_epoch               = 3290
final learning rate                = 1e-5
model / EMA state entries          = 134 / 134
optimizer state entries            = 134
RNG state                          = Python/NumPy/Torch CPU/Torch CUDA/loader完整
checkpoint float values scanned    = 38,576,398
non-finite checkpoint float values = 0
```

正式 checkpoint：

```text
path   = code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_crossfit_fold4/checkpoints/final.pt
size   = 154,563,453 bytes
SHA256 = 83B8EA74E5E0FB4D9AFAC2D183D7B84549EC1FA5CE766EF047A2B4CEC696AE64
```

`latest.pt` 与 `checkpoints/final.pt` 的大小和 SHA256 完全一致。五折总体合同复核结果：

```text
folds                              = 5
held-out counts                    = 11 / 11 / 11 / 11 / 12
fit counts                         = 45 / 45 / 45 / 45 / 44
training seeds                     = 20260740..20260744
held-out rows total / unique       = 56 / 56
each subject held out exactly once = true
each fit set is exact complement   = true
Stage / promotion unique count     = 1 / 1
Phase A / implementation unique    = 1 / 1
all test_used                      = false
```

因此 fold4 正式接受，五折训练为 **5/5 完成**，且56例 OOF 覆盖合同已在导出前通过。现在只授权统一运行 `run_stage1_export_oof.sh`，固定使用 DDIM100、CFG1.5、FP32；不得改变 sampler 或单折重采样。导出完成后必须先检查 `oof_export_summary.json` 和56例恰好一次覆盖，再运行独立 OOF audit。当前仍未授权 Stage 2、test 或 Step18。

### 42.18 2026-07-24 Stage 1 五折 OOF low 正式导出并通过完整性复核

服务器完成统一 OOF 导出，本地下载目录：

```text
code/ultra/16c_multiscale_latent_diffusion/oof/step16c_stage1_crossfit_v1
```

正式文件身份：

```text
stage1_train_oof_low.pt
size   = 10,108,369 bytes
SHA256 = 82CAB9627E0B8DB03E45D59985B442440500E4ECA23E9BACE5390B13A8A42DE2

oof_export_summary.json
size   = 2,728 bytes
SHA256 = 34EF8F3DA2BC4A038B2FADE8DC3554F7DC3F5EFBD694EF941573ACF401149C6E
```

summary 和 payload 内部均记录：

```text
status                             = OOF_EXPORT_REQUIRES_INDEPENDENT_AUDIT
subject count                      = 56
fold counts                        = 11 / 11 / 11 / 11 / 12
training seeds                     = 20260740..20260744
sampling seeds                     = 20260801..20260805
DDIM steps                         = 100
guidance scale                     = 1.5
sampler                            = deterministic_ddim_v_eta0
precision                          = fp32
official validation used           = false
test used                          = false
paired generated-to-real error     = forbidden / invalid
```

未依赖 summary 自报，直接解析 `.pt` payload 后完成以下复核：

```text
metadata rows                      = 56
unique output/source/subject IDs   = 56 / 56 / 56
each row maps to registered fold   = true
subject absent from its fit set    = true
fit-subject lists exact match      = true
checkpoint hashes exact match      = true
row contract errors                = []
```

张量合同与数值完整性：

```text
oof_low_normalized                 = [56,2,16,16,16]
oof_low                            = [56,2,16,16,16]
lesion_null_low_normalized         = [56,2,16,16,16]
lesion_null_low                    = [56,2,16,16,16]
fold_low_mean / fold_low_std       = [56,2] / [56,2]
conditions_16                      = [56,3,16,16,16]
all tensor values finite           = true
all fold std positive              = true
matched denormalization max error  = 0.0
null denormalization max error     = 0.0
payload hash matches summary       = true
promotion hash matches summary     = true
```

因此 OOF 导出完整性正式 PASS，可以运行 `run_stage1_audit_oof.sh` 做独立 numeric、leakage、condition-response、manifold、near-copy、decoder support 与三视图审计。该导出本身仍不是 OOF gate PASS；只有 audit 状态为 `NUMERIC_PASS_REQUIRES_OOF_VISUAL_REVIEW`、`flags=[]`，且三张 montage 人工复核通过并记录 `OOF_VISUAL_GATE.json` 后，才授权 Stage 2。当前仍不得访问 test 或进入 Step18。

### 42.19 2026-07-24 Stage 1 OOF numeric audit 与三视图人工复核 PASS

服务器完成独立 OOF audit，本地目录：

```text
code/ultra/16c_multiscale_latent_diffusion/evaluation/step16c_stage1_crossfit_oof_gate
```

机器审计状态符合预注册预期：

```text
status = NUMERIC_PASS_REQUIRES_OOF_VISUAL_REVIEW
flags  = []
```

全部冻结检查项为 true：张量有限、56例训练集恰好一次覆盖、fold counts 冻结、零 subject leakage、五折 manifold fraction 均不低于0.90、无精确或近复制、56个 OOF 样本唯一、归一化均值/标准差合理、病灶条件响应局部化且覆盖多数病例、decoder support 误差在校准上限内、own-condition 优于 shifted-condition、正式 validation/test 未使用，并明确禁止随机生成与真实病例的配对误差。

核心量化结果：

```text
fold manifold fractions            = 1.0 / 1.0 / 1.0 / 1.0 / 1.0
generated NN-to-fit medians         = 0.50420 / 0.49488 / 0.50868 / 0.47509 / 0.39972
generated NN-to-fit minima          = 0.36752 / 0.35677 / 0.35869 / 0.42849 / 0.34236
normalized channel means            = [-0.0015810, -0.0002278]
normalized channel stds             = [1.0116978, 1.0138365]
condition response ratio median      = 5.18437
condition response fraction > 1      = 1.000 (56/56)
registered support MAE limit         = 0.62709
OOF support MAE median / mean         = 0.31999 / 0.29406
OOF support soft Dice median          = 0.60196
shifted-condition support MAE mean    = 0.33979
own-condition mean better             = true
```

三张 montage 覆盖五折首尾各1例，共10例：

```text
015,437,062,454,010,438,105,452,072,456
```

人工逐例复核 sagittal/coronal/axial 后结论为 **PASS**：所有 OOF-low 均保留完整连续脑轮廓、合理的左右/前后布局和主要低频结构；未见空脑、整体断裂、大块脑外高亮、条纹伪影、结构塌缩、某折系统性失败或跨病例复制。可见的体素块状、边界平滑与局部细节不足符合冻结的 `16x16x16` Stage 1 职责，应由 Stage 2 residual 恢复；OOF 随机生成并非真实病例配对重建，因此 true-low 与 OOF-low 的局部差异不是拒绝理由。

正式证据哈希：

```text
audit summary SHA256 = 054E62DAC9B562F8AAB2BE42707EF36B55B1815680036E45ADE9125EE444217B
sagittal SHA256      = A005CD817269089FBD48DE650F57CABEEAA45E4AD4CDF9D049C23F9B33593C8E
coronal SHA256       = 54969BD3A561D960A1EAF0CA619CCD4A2D8A74743BDBE0D6C72D71E3F70A2BBA
axial SHA256         = 7C79DF47760FAD2835B1330C0A47BC9E91E67ADE0D9E9A28B069D8CFA7B5F9CB
```

截至本节，numeric audit 和人工视觉判断均已 PASS，但服务器尚未生成正式 `OOF_VISUAL_GATE.json`，所以 Stage 2 机器可验证授权尚未落盘。下一步必须运行 `run_stage1_record_oof_gate.sh`，由脚本重新绑定 payload、audit、三张 montage 和 promotion 哈希。gate 生成后需再次复核其字段与 SHA256；在此之前不得开始 Stage 2，且无论 gate 是否 PASS，仍不得访问 test 或进入 Step18。

### 42.20 2026-07-24 Stage 1 OOF 正式 visual gate 已在服务器生成并 PASS

服务器已成功运行 `run_stage1_record_oof_gate.sh`，终端输出：

```text
[done] OOF visual gate PASS -> code/ultra/16c_multiscale_latent_diffusion/evaluation/step16c_stage1_crossfit_oof_gate/OOF_VISUAL_GATE.json
```

截图中正式 gate 的关键字段为：

```text
gate                         = step16c_stage1_crossfit_oof_visual
status                       = PASS
manual_decision              = true
reviewer                     = jackey+Codex
recorded_utc                 = 2026-07-24T08:18:15.246634+00:00
audit_status                 = NUMERIC_PASS_REQUIRES_OOF_VISUAL_REVIEW
stage2_authorized            = true
test_access_authorized       = false
test_used                    = false
next_authorized_stage        = stage2_residual_implementation_and_validation
```

gate 绑定的证据哈希与本地此前独立复核结果一致：

```text
OOF payload SHA256           = 82CAB9627E0B8DB03E45D59985B442440500E4ECA23E9BACE5390B13A8A42DE2
audit summary SHA256         = 054E62DAC9B562F8AAB2BE42707EF36B55B1815680036E45ADE9125EE444217B
sagittal montage SHA256      = A005CD817269089FBD48DE650F57CABEEAA45E4AD4CDF9D049C23F9B33593C8E
coronal montage SHA256       = 54969BD3A561D960A1EAF0CA619CCD4A2D8A74743BDBE0D6C72D71E3F70A2BBA
axial montage SHA256         = 7C79DF47760FAD2835B1330C0A47BC9E91E67ADE0D9E9A28B069D8CFA7B5F9CB
promotion SHA256             = CB12D3A7F6180CF981BE09C5BA1FE81D448EEB413FF1E6947BC22669223A009E
```

因此 Stage 1 的双种子验证、五折 train-only cross-fitting、56例 OOF low 导出、独立 numeric audit、三视图人工复核与正式 visual gate 已形成完整 PASS 证据链。**Stage 2 residual 的实现和 validation 现已正式授权**。该授权不等于 Stage 2 已成功，也不授权 test 或 Step18；Stage 2 仍需独立设计、训练、固定 validation gate 和人工复核。

截至本节记录时，本地目录尚未同步服务器生成的 `OOF_VISUAL_GATE.json`，因此 gate 文件本身的本地 SHA256 仍待归档。下一步先将该 JSON 下载至相同 evaluation 目录并复核文件哈希，然后再开始 Stage 2 residual 的代码实现。

### 42.21 2026-07-24 OOF visual gate 已同步本地；发现并冻结 promotion 版本差异

服务器生成的 `OOF_VISUAL_GATE.json` 已同步到本地，文件身份：

```text
path   = code/ultra/16c_multiscale_latent_diffusion/evaluation/step16c_stage1_crossfit_oof_gate/OOF_VISUAL_GATE.json
size   = 1,613 bytes
SHA256 = D05058D9AFC23184F9BF9B86B794149A79651340247132C9824122882F6A3FAA
```

本地逐项重算结果：

```text
gate status / manual decision      = PASS / true
stage2 authorized                  = true
test access authorized / test used = false / false
OOF payload hash match             = true
audit summary hash match           = true
sagittal montage hash match        = true
coronal montage hash match         = true
axial montage hash match           = true
```

但同时再次确认一个既有、关键的版本差异：

```text
formal server promotion required  = CB12D3A7F6180CF981BE09C5BA1FE81D448EEB413FF1E6947BC22669223A009E
current local promotion SHA256     = D5FE3F6C1DB2ACC02CBFC4BF9791633EF8D121E489F1B606096FB5FC262B2C45
promotion match                    = false
```

正式服务器 gate、五个 cross-fit checkpoints 和 OOF audit 均绑定 `CB12...A009E`；本地 `evaluation/STAGE1_TWO_SEED_PROMOTION.json` 仍是旧的 `D5FE...B2C45`。**不得将本地旧 promotion 上传并覆盖服务器正式版本，也不得用本地旧文件启动 Stage 2 合同验证。** 必须从服务器下载正式 `STAGE1_TWO_SEED_PROMOTION.json` 覆盖本地同名文件，并在覆盖后确认 SHA256 精确为 `CB12D3...A009E`。

结论：Stage 1 / OOF gate 在服务器正式证据链中仍为 PASS，Stage 2 residual 实现和 validation 的科学授权有效；当前只暂停本地 Stage 2 文件实施，等待 promotion 正式版本同步，以避免后续代码或上传操作污染已经冻结的证据链。test 与 Step18 仍未授权。

### 42.22 2026-07-24 正式 promotion 已同步，本地 Stage 2 暂停解除

服务器正式 `STAGE1_TWO_SEED_PROMOTION.json` 已覆盖本地旧版本，重新计算结果：

```text
path   = code/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE1_TWO_SEED_PROMOTION.json
size   = 2,265 bytes
SHA256 = CB12D3A7F6180CF981BE09C5BA1FE81D448EEB413FF1E6947BC22669223A009E
status = PASS
seeds  = 20260724,20260725
```

对完整下游证据链再次逐项核对：

```text
seed 20260724 gate hash match      = true
seed 20260725 gate hash match      = true
five cross-fit contracts match     = true
OOF export promotion match         = true
OOF audit promotion match          = true
OOF visual gate promotion match    = true
five contracts test_used=false     = true
OOF gate stage2_authorized          = true
OOF gate test_access_authorized     = false
OOF gate test_used                  = false
```

旧的本地 `D5FE...B2C45` promotion 已不再位于正式路径，版本差异问题关闭。至此本地与服务器关于 Stage 1 双种子 promotion、五折训练、OOF 导出、独立 audit 和 OOF visual gate 的证据身份完全一致。

结论：**本地 Stage 2 residual 实现暂停正式解除，可开始 Stage 2 的科学设计、代码实现与固定 validation 流程。** 这仍不是 Stage 2 结果 PASS；Stage 2 必须使用56例 leakage-free OOF low 作为训练条件，正式10例 validation 只用于预注册的模型选择和 gate，16例 test 继续物理隔离，Step18 继续禁止。

### 42.23 2026-07-24 Step16C Stage 2 Q-residual 代码完成，待服务器 smoke

已在下列目录完成 Stage 2 residual diffusion 的独立实现：

```text
code/ultra/16c_multiscale_latent_diffusion/
```

冻结的代数分解为：

```text
D = avg_pool3d(kernel=4,stride=4)
U = nearest repeat-interleave factor=4
Q = I - UD

low      = D(parent), shape 2x16x16x16
residual = Q(parent), shape 2x64x64x64
parent   = U(low) + residual
D(residual) = 0
D(parent)   = low
```

训练时对 residual target、Gaussian noise、网络 v prediction 全部执行 `Q` 投影；投影噪声乘以 `sqrt(64/63)` 恢复单位边际方差。采样时对网络输出、DDIM clean/noise estimate、每个反向步和最终 residual 均重新投影。因此 Stage 2 在代数上不能改写 Stage 1 已确定的每个 `4x4x4` block 均值。

训练条件按预注册期望比例混合：

```text
50% true low
50% leakage-free five-fold OOF generated low
```

OOF low 是同条件随机生成，不是对应真实病例的配对预测。代码明确禁止把随机生成结果解释为 paired prediction，也不计算随机生成图像对真实 validation 病例的 MAE/PSNR/SSIM。正式 checkpoint selection 使用固定10例 validation 上：

```text
0.5 * true-low oracle fixed projected v-MSE
+ 0.5 * two independent Stage1-seed generated-low fixed projected v-MSE
```

正式训练合同已在 Python 入口中锁定，任何静默偏离都会直接报错：

```text
architecture                 = full-volume 3D U-Net, 64->32->16->8
base channels                = 24
physical batch               = 1
gradient accumulation        = 4
effective batch              = 4
epochs                       = 400
validation interval          = 10 epochs
early-stop patience          = 20 evaluations
optimizer                    = AdamW, lr=1e-4
EMA                          = 0.999
diffusion                    = cosine 1000-step v-prediction
formal validation sampler    = projected DDIM100, CFG1.0, FP32
formal training seeds        = 20260726, 20260727
test access                  = false
```

新增 Python 文件：

```text
scripts/stage2_common.py
scripts/train_stage2_residual.py
scripts/sample_stage2_validation.py
scripts/audit_stage2_validation.py
scripts/record_stage2_gate.py
scripts/promote_stage2_two_seeds.py
```

新增运行入口与中文教程：

```text
run_stage2_smoke.sh
run_stage2_train.sh
run_stage2_sample_val.sh
run_stage2_audit_val.sh
run_stage2_record_gate.sh
run_stage2_promote_two_seeds.sh
STAGE2_README_ZH.md
```

固定 validation panel 每例包括2个 true-low oracle residual、4个由两个独立 Stage1 seed 提供 generated-low 的端到端 residual，以及1个固定 low/固定噪声的 lesion-null counterfactual。独立 audit 检查 Q 子空间、low 精确保持、residual manifold、近复制、多样性、条件响应、decoder anatomical support 和梯度能量恢复；三视图列顺序为：

```text
condition | true-full | true-low-only | oracle+Qres | generated-low-only | end-to-end+Qres
```

代码复核中发现并修复了三项会影响实际运行或人工判读的问题：

1. 将 Python 3.10 的 `X | Y` 类型注解改为 Python 3.9 兼容写法，以匹配服务器 `infants` 环境；
2. 补齐训练合同所需的 `CONDITION_CHANNEL_NAMES` 导入，避免启动后 `NameError`；
3. Stage 2 condition 是 `64^3`，不能复用 Stage 1 按 `16^3 -> 128^3` 的切片映射；已改为严格的 `64^3 -> 128^3` support-weighted center 和 condition panel，避免三视图错误地切到体积边缘。

静态验证结果：

```text
6 Stage 2 Python files py_compile = PASS
6 Stage 2 Python files Python 3.9 grammar parse = PASS
Python 3.9-incompatible PEP604 annotations = 0
undefined global-name static audit = PASS（仅内建 __file__）
dataset / OOF / Stage1 sample actual PT key schema = PASS
6 Stage 2 Bash entries bash -n = PASS
Bash line endings = LF
local real torch forward/backward = 未执行（本机无 PyTorch/CUDA runtime）
```

因此当前代码状态是“实现和静态合同检查完成”，不是“Stage 2 模型质量 PASS”。上传服务器后只允许先运行：

```bash
cd ~/Projects/Generation\ Learning
conda activate infants

DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_smoke.sh
```

smoke 仅检查完整证据链、一次小模型前后向、固定 validation、checkpoint 写入、显存和 Q 合同。预期输出目录：

```text
code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage2_qres64_smoke
```

在复核该目录之前，不授权正式 seed `20260726`。16例 test、Step18 和任何 test-driven 调参继续禁止。

### 42.24 2026-07-24 Step16C Stage 2 基础 smoke 完整通过

服务器已完成并同步下列 smoke 目录：

```text
code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage2_qres64_smoke
```

运行状态与合同：

```text
status                         = TRAINING_COMPLETE_REQUIRES_ORACLE_AND_END_TO_END_GATES
formal                         = false
epochs completed               = 1
training batches               = 2
optimizer updates              = 2
base channels / time dim       = 8 / 32
physical/effective batch       = 1 / 1
AMP                            = false
activation checkpointing       = true
test access / test used        = false / false
generation quality established = false
```

数值结果：

```text
train weighted projected v-MSE          = 1.0793854594
fixed oracle validation v-MSE           = 1.2136538982
fixed generated-low validation v-MSE    = 1.2136539400
fixed mixed selection score             = 1.2136539191
OOF / true-low examples                  = 1 / 1
observed OOF fraction                    = 0.5
non-finite JSON numeric values           = 0
```

一轮小模型中 oracle 与 generated-low validation loss 几乎相同是合理的：输出层为零初始化且只训练了两次更新，网络尚未学到足以区分两类 low 条件的 residual 结构。该数值不能用于判断正式生成质量，也不能与 Stage 1 或其他模型的最终 loss 横向比较。smoke 的 cosine scheduler 只有2个总更新，因此末尾学习率到达 `5e-6`；这是一次性 smoke 的预期结果，不是正式400 epoch训练的学习率轨迹。

checkpoint 完整性：

```text
latest.pt size                   = 8,079,453 bytes
best.pt size                     = 8,079,453 bytes
epoch_0001.pt size               = 8,079,453 bytes
three checkpoint SHA256          = BF130ED8A26F3E3A7A0381E971CF93BCCFB57757EF652DBD6797C48B7EC4A6AE
archive structural test          = PASS
checkpoint required-key schema   = PASS
best epoch                       = 1
```

三个 checkpoint 字节完全一致，说明 epoch 1 同时是 latest、best 和固定保存点，没有部分写入或复制漂移。checkpoint 包含 model、EMA、optimizer、scheduler、scaler、history、run contract、best state、完整 RNG state 和 `test_used=false`。

服务器运行实现哈希与本地当前代码逐字节一致：

```text
stage2_common.py          = 7CC3B4D29E5C46F7ECFE664DA51F911261729B958D5EA1F6007CA3FA7F7159AF
train_stage2_residual.py  = 9120FCFB318DB4D2C15BA20C64871808CF05B8D40A81A9E52732E0B322AF6AB1
```

Phase A、Autoencoder、latent、Stage 1双种子promotion、两个 Stage 1 validation gates/samples、五折 OOF payload、OOF audit、OOF visual gate及三张 montage 的哈希均被 `run_contract.json` 完整绑定；训练能够开始也证明入口处完整证据校验已通过。residual RMS 为 `[0.5383372903, 0.6026109457]`，low mean/std 与冻结的56例 train-only统计一致。正式 validation 10例 subject 顺序固定为 `014,101,109,178,234,290,336,373,440,447`，未访问16例 test。

结论：**Stage 2 基础 smoke PASS，代码执行链、训练/validation、保存恢复所需状态和证据隔离均成立。** 这仍不证明正式 `base_channels=24` 模型的显存可行性或生成质量；本次输出未记录峰值显存。下一步可启动 seed `20260726` 的冻结正式训练。如果正式架构在第一次前后向发生 OOM，应停止并记录，不得为单个 seed 私自更改正式合同；需先统一修订并重新登记两个 seed 的共同配置。test 与 Step18 继续锁定。

### 42.25 2026-07-24 正式 Stage 2 启动前增加 train-only 容量探针

用户补充：`base_channels=24` 实际运行时观察到约 `1.5 GB / 22 GB` 显存占用，而不是仅指基础 smoke 的 `base_channels=8`。这说明原正式 Stage 2 容量可能偏保守，但界面瞬时占用不是可归档的 CUDA peak，且增大 batch 不会增加模型参数容量。因此优先评估增大 `base_channels`，保持物理 batch 1 和完整 `64^3` 训练。

不需要重训以下冻结阶段：

```text
Step14D highres_c2_s64 Autoencoder
Step14D re-encoded 64^3 latents
Step16C Stage1 two formal seeds
five-fold Stage1 cross-fitting / 56-case OOF low
OOF numeric and visual gates
```

这些对象只作为 Stage 2 输入，Stage 2 U-Net 容量变化不会改变其数据合同。正式 Stage 2 seed `20260726/20260727` 尚未开始，因此可在两者启动前统一修订 Stage 2 模型合同，不构成重训或 seed 间不公平。

新增纯 train-split 容量探针：

```text
scripts/probe_stage2_capacity.py
run_stage2_capacity_probe.sh
```

探针执行一次与正式训练一致的 AMP、activation checkpointing、cosine v-prediction、weighted projected v-MSE、反向传播、gradient clipping 和 AdamW step；强制确认 AdamW 状态已实际分配，并记录：

```text
trainable parameter count
optimizer state elements
CUDA peak allocated / reserved GiB
CUDA allocated / reserved / free after step
loss and pre-clip gradient norm
D(clean/noise/noisy/target/prediction) max abs
GPU / Python / PyTorch / CUDA runtime identity
complete frozen Stage 2 input hashes
```

数据仅使用 train split 的 leakage-free OOF low，不访问10例 official validation或16例test，不保存候选 checkpoint，也不得根据该探针做质量选择。首个候选为 `base_channels=40`、physical batch 1；相对原 `base_channels=24`，主要卷积参数容量约按通道平方增长，理论尺度约为 `(40/24)^2 = 2.78`，但是否接受必须以真实 peak memory JSON 为准。

本地静态检查：

```text
Python 3.9 grammar parse / py_compile = PASS
undefined global-name audit          = PASS
Bash bash -n                         = PASS
Bash line endings                    = LF
local CUDA execution                 = 未执行（本机无 PyTorch/CUDA）
```

服务器下一步仅运行：

```bash
cd ~/Projects/Generation\ Learning
conda activate infants

BASE_CHANNELS=40 \
BATCH_SIZE=1 \
DEVICE=cuda \
OUTPUT_NAME=base40_bs1 \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_capacity_probe.sh
```

预期输出：

```text
code/ultra/16c_multiscale_latent_diffusion/audit/stage2_capacity/base40_bs1.json
```

在该 JSON 复核前，正式 Python 合同仍保持 `base_channels=24`，不得启动正式 seed。探针通过后再一次性修改 Python formal validator、`run_stage2_train.sh`、中文教程和交接记录，使两个正式 seed 共同使用同一新容量。test 与 Step18 继续锁定。

### 42.26 2026-07-24 交接文档重构为当前课题总入口

为避免新对话只读取早期记录而误判进度，已更新文档顶部时间和一句话状态，并新增 `A. 当前交接总览`。总览现在明确记录：

```text
课题最终科学目标
固定56/10/16数据边界
已完成且不得无故返工的阶段
关键正向结论和Step16B失败边界
Stage2 Q-residual科学合同
当前唯一允许的base40 train-only容量探针
容量探针预冻结的17 GiB判定阈值与base32 fallback
Stage2两个正式seed到双种子promotion的顺序
一次性final test注册与禁止test回调规则
正式训练增强数据的provenance要求
Step18公平多seed下游验证路线
统计分析、论文整理、风险表和当前禁止事项
新对话必须优先读取的文件路径
```

历史章节和此前所有数值、哈希、PASS/FAIL记录均保留，没有用新总结覆盖旧证据。当前机器状态仍是：Stage2基础smoke PASS，容量探针代码本地完成，`base40_bs1.json`尚未生成，正式validator仍锁定base24，正式seed `20260726/20260727`、16例test和Step18继续禁止启动。

### 42.27 2026-07-24 Stage 2 base40容量探针 PASS，正式双seed合同冻结

服务器已完成：

```text
code/ultra/16c_multiscale_latent_diffusion/audit/stage2_capacity/base40_bs1.json
size   = 4,520 bytes
SHA256 = 69C6D980717593ADE0863DAE0421332963205E62BEC8A60013E487BFF4AF4BA5
```

机器与模型：

```text
GPU                         = NVIDIA GeForce RTX 2080 Ti
reported total VRAM         = 21.482849 GiB
Python / PyTorch / CUDA     = 3.9.25 / 2.7.1+cu118 / 11.8
base channels / time dim    = 40 / 192
trainable parameters        = 12,003,834
AdamW state elements        = 24,007,850
AMP / checkpointing         = true / true
physical batch              = 1
```

真实一次前后向与AdamW step：

```text
weighted projected v-MSE    = 1.0686130524
gradient norm before clip   = 2.0799119473
peak allocated              = 0.781696 GiB
peak reserved               = 1.091797 GiB
allocated after step        = 0.262271 GiB
reserved after step         = 1.091797 GiB
free after step             = 19.151855 GiB
source subject              = 010
low source                  = leakage-free OOF train-only
```

Q合同：

```text
D(clean) max abs            = 5.51343e-7
D(noise) max abs            = 1.43191e-7
D(noisy) max abs            = 3.27826e-7
D(target) max abs           = 1.28523e-7
D(prediction) max abs       = 0
registered maximum          < 1e-5
```

`official_validation_used=false`、`test_used=false`，输入证据链及三个实现哈希均与本地运行前代码完全一致。loss和gradient均finite，AdamW状态元素非零，证明峰值统计包含第一次优化器状态分配而不是仅forward。

该结果满足42.26之前已冻结的全部判定规则，尤其 `peak_reserved=1.092 GiB <= 17 GiB`。因此按预注册决策，正式Stage2容量从原24统一提升并冻结为 `base_channels=40`。不继续测试48/64：显存可用只证明硬件能容纳，不证明56例数据上的泛化收益；继续追大会违反“base40通过即采用40”的事前规则并增加过拟合和选择偏差。

已修改：

```text
scripts/train_stage2_residual.py formal base_channels: 24 -> 40
scripts/train_stage2_residual.py parser default:       24 -> 40
run_stage2_train.sh default BASE_CHANNELS:              24 -> 40
STAGE2_README_ZH.md formal commands and evidence:       updated
STEP14C_HANDOFF_ZH.md current status/route/risk:         updated
```

修改后验证与身份：

```text
7 Stage2 Python files Python3.9 parse/py_compile/global audit = PASS
7 Stage2 Bash entries bash -n                                 = PASS
train_stage2_residual.py SHA256 = B0BB0AFE37FFF82495889C11F342A1D2EEB1D9B6218B56ADFE0D75DE536C7362
run_stage2_train.sh SHA256       = 3AFE38632EFE2F937AAB6F63682A1C10A173E212FC087E1FDCC94DB6A35C1A55
STAGE2_README_ZH.md SHA256        = 7B428DEEEB81E153736AD6A898836528FC8A0337AD4D2C2A796EA9EA3ED55A84
```

当前唯一授权的下一步是把上述最新训练文件上传服务器，启动正式seed `20260726`，使用base40、physical batch1、gradient accumulation4、effective batch4、400 epochs。第二个seed、test与Step18仍未授权。

### 42.28 2026-07-24 并行 base24 seed20260726 完整训练通过，归档为容量消融

用户在base40容量决策完成前已经启动旧正式base24训练；该任务在base40合同冻结后完成并同步。实际目录：

```text
code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage2_qres64_seed20260726
```

合同身份：

```text
formal                         = true
stage                          = step16c_stage2_qres64_v1
training seed                  = 20260726
base channels / time dim       = 24 / 192
physical/effective batch       = 1 / 4
maximum epochs / early stop    = 400 / patience 20 evaluations
optimizer steps per epoch      = 14
AMP / deterministic            = true / true
training code SHA256           = 9120FCFB318DB4D2C15BA20C64871808CF05B8D40A81A9E52732E0B322AF6AB1
test access / test used        = false / false
```

该哈希是容量修订前的原正式base24训练代码；`stage2_common.py`仍为 `7CC3B4...7159AF`，完整Phase A、Stage1双seed、OOF和validation sample证据哈希均与冻结链一致。因此训练不是错误命令、损坏checkpoint或数据泄漏；它是在协议切换期间完成的旧合同正式运行。

训练完整性：

```text
status                         = TRAINING_COMPLETE_REQUIRES_ORACLE_AND_END_TO_END_GATES
epochs completed               = 400 / 400
history rows                   = 400（epoch 1..400连续）
fixed validation evaluations   = 41
non-finite numeric values      = 0
total OOF / true-low exposures = 11,227 / 11,173
overall OOF fraction           = 0.501205
best epoch                     = 400
best mixed score               = 0.3126404542
generation quality established = false
```

固定validation趋势：

| epoch | oracle v-MSE | generated-low v-MSE | mixed score |
|---:|---:|---:|---:|
| 1 | 1.288582 | 1.288599 | 1.288591 |
| 100 | 0.652758 | 0.660235 | 0.656497 |
| 200 | 0.367295 | 0.382916 | 0.375106 |
| 300 | 0.317384 | 0.330623 | 0.324003 |
| 400 | 0.305866 | 0.319414 | 0.312640 |

mixed score从epoch1到400下降约75.7%，41次evaluation连续改善；最后100 epoch仍改善约0.01136，但幅度已明显减小，且cosine学习率在epoch400到达预设 `5e-6`。train v-MSE前20 epoch中位数为 `0.882064`，后20 epoch中位数为 `0.354588`。generated-low最终误差比oracle高约 `0.01355`，说明存在预期的low分布偏移，但没有数值爆炸。

checkpoint：

```text
best.pt / latest.pt / epoch_0400.pt size = 73,160,669 bytes
shared SHA256 = 8DECEEF7E81A955312ACF7C839A86C3A1F2820B04DB878DBB17CC1C3048E0D6E
epoch_0100 SHA256 = E08FD87B648982527552E0B8E210D3E2057B4CF2AC6F7961D181E087705577BF
epoch_0200 SHA256 = C50D7D0DE909FDDC2F3860AADFEB5AE063A50380CB1313369B01539643A9141F
epoch_0300 SHA256 = 977C70AD41E350D2FD61C1A24D8F631DDBEDAF4C5AC80FA11F07739C336A8FEF
```

六个checkpoint ZIP结构与必需key schema均PASS；latest/best/epoch400字节一致，符合best epoch为400，没有部分写入。模型、EMA、optimizer、scheduler、scaler、history、RNG和test隔离字段均存在。

科学身份必须分开：

1. **训练执行判定：PASS。** base24模型确实完成了科学合同内的完整优化和checkpoint selection。
2. **生成质量判定：尚未建立。** 没有运行固定oracle/end-to-end sampling、numeric audit或人工gate。
3. **最终promotion资格：不具备。** base40正式容量已经在读取本次曲线前依据纯train-only硬件规则冻结；base24不能与未来base40 seed混成一对双seed重复。
4. **保留价值：受控容量消融。** 它可作为“原保守容量训练可行且收敛”的历史证据；如论文确需base24生成消融，必须以后使用字节哈希为 `9120...` 的旧训练实现建立单独、不可与主线混淆的审计流程。

为防止新base40运行覆盖此目录，已把所有正式Stage2脚本默认运行名改为：

```text
step16c_stage2_qres64_bc40_seed20260726
step16c_stage2_qres64_bc40_seed20260727
```

并同步更新sample、audit、record-gate、two-seed promotion和教程路径。当前主线下一步仍是上传最新代码后启动 `step16c_stage2_qres64_bc40_seed20260726`；不要删除base24结果，不要对base24运行当前base40 sampler，也不要启动第二个seed或test。

冲突修复后再次执行7个Bash入口的 `bash -n` 全部PASS。当前主线文件身份：

```text
train_stage2_residual.py        B0BB0AFE37FFF82495889C11F342A1D2EEB1D9B6218B56ADFE0D75DE536C7362
run_stage2_train.sh             4599255D2F266D8302C10264DAF2A7025E48EDDC55103AF7C1C5149F6F2D4B4F
run_stage2_sample_val.sh        84ACC74AEECD5FD1E83C4FF50A4DBFE7DEBF7A8542FF1F35F6B2229351A45293
run_stage2_audit_val.sh         90B8DA9BD14CB86A77FBA44763B44FA48A283BF7A87CF56592A185E32B1C9B9F
run_stage2_record_gate.sh       B53BFF42C59E701BE83947A9949DC003780BE6B422507900D4B226C612D03B81
run_stage2_promote_two_seeds.sh BB1A49CE947577D3B2D9EE12C5539BE4EE00B24151BE68F3F97855511A8F6F4D
STAGE2_README_ZH.md             CE3164A653BB27B582F43431A5DC3F65DA01507998B8BF0DD0422ACCA2456B28
```

### 42.29 2026-07-24 注册base24与base40单种子容量消融

用户决定在保留完整base24结果的基础上，再训练base40，并科学比较两个容量。比较协议冻结为：

```text
training seed                  = 20260726（两边相同）
epochs                         = 400
physical/effective batch       = 1 / 4
唯一模型变量                   = base_channels 24 vs 40
validation subjects            = 固定10例且顺序相同
sampler                        = projected DDIM100, CFG1.0, FP32
oracle/end-to-end sample seeds = 两边完全相同
test used                      = false
scientific role                = exploratory single-seed capacity ablation
```

为安全读取旧base24 checkpoint，`sample_stage2_validation.py`与`audit_stage2_validation.py`新增
`--allow-archived-base24`。该参数不是关闭provenance校验，只对白名单中的精确合同放行：base24、
seed20260726、400 epochs、batch1、accumulation4、formal/test隔离成立，且旧训练实现哈希必须是
`9120FCFB...AF6AB1`、旧`stage2_common.py`哈希必须是`7CC3B4D...7159AF`。默认入口仍拒绝任何
不匹配当前实现的checkpoint。Bash入口通过 `ARCHIVED_BASE24=1` 显式启用此归档模式。

新增：

```text
scripts/compare_stage2_capacity_ablation.py
run_stage2_compare_capacity_ablation.sh
```

比较程序在读取结果前强制核对：两边训练合同除`base_channels`和实现哈希外完全相同；训练完整；
相同10例validation；相同DDIM、CFG、FP32和采样seed；输入证据链一致；两边numeric audit均PASS；
全链`test_used=false`。输出并排数值CSV/JSON/中文MD、固定validation训练曲线，以及10例三视图中
base24/base40 oracle与end-to-end逐行并排图。

它不会计算随机生成到真实病例的paired MAE/PSNR/SSIM，不构造未经注册的综合分数，不自动宣布winner。
容量消融必须人工逐病例检查全部三视图。由于base40容量在查看这组validation生成结果前已经按train-only
规则冻结，该消融不用于事后改选主线；正式路线仍是base40 seed20260726 gate PASS后，再训练完全相同配置的
seed20260727，之后才做双seed promotion。16例test和Step18继续锁定。

当前下一步顺序：上传本次Stage2文件；训练base40 seed20260726；分别完成base24与base40固定采样和numeric
audit；两边numeric PASS后运行容量比较；将三视图同步回本地交由Codex和用户复核。完整命令已写入
`code/ultra/16c_multiscale_latent_diffusion/STAGE2_README_ZH.md`第8节。

本地完成的实现验证：

```text
3个Python入口的Python 3.9 grammar parse = PASS
3个Python入口的py_compile              = PASS（本机Python 3.13）
pyflakes / flake8 undefined-name检查   = PASS
audit导入sample兼容函数                = PASS，无循环导入
3个新增/修改Bash入口bash -n            = PASS
Bash脚本行尾                           = LF（CRLF=0）
未设置ARCHIVED_BASE24时零参数展开       = PASS
精确归档base24 + 显式授权               = PASS
精确归档base24 + 未显式授权             = 正确拒绝
临时双容量fixture端到端比较             = PASS，7/7预期输出生成
本地真实CUDA采样                        = 未执行（必须在服务器infants环境完成）
```

最终上传身份：

```text
sample_stage2_validation.py            CF20E0B8339E7043DB911BFB9934F7166FB6270C598F8D5B6A4FE02AA12C5BB3
audit_stage2_validation.py             37C56DECF977924FA48FB33400F7D44F0124D02E1009EAD280A8CB3A954951CE
compare_stage2_capacity_ablation.py    50665CFFDBBA364C6FFF5DDF496E7BD21A4581FB6BCF964CA832BA677C8876AF
run_stage2_sample_val.sh               0DD6A7492764F128FDF56811DB4D8B22696C65FE426B9545AF5027B512B3E2B2
run_stage2_audit_val.sh                088439D2C3311FA514472387C0E9864F8DD60C232905408BD9808B8258C62CBF
run_stage2_compare_capacity_ablation.sh A78636567362EBB0D0F20229EFD9706938A24F21C1F6638A8541FEAFC333B93C
```

### 42.30 2026-07-24 Stage2 base40 seed20260726训练、双容量numeric audit及视觉复核PASS

服务器完成正式base40训练：

```text
run                         = step16c_stage2_qres64_bc40_seed20260726
formal / training seed      = true / 20260726
base channels / time dim    = 40 / 192
physical/effective batch    = 1 / 4
epochs/history/val points   = 400 / 400 / 41
best epoch                  = 400
best mixed selection score  = 0.28527840580791236
non-finite values           = 0
overall OOF fraction        = 0.4980803571
test used                   = false
best checkpoint SHA256      = 753C72A16E2092DC09158A96F5B3C84F762C12658D179E23C876E3CFE2D25B7D
train implementation SHA256 = B0BB0AFE37FFF82495889C11F342A1D2EEB1D9B6218B56ADFE0D75DE536C7362
```

固定validation mixed score：

| epoch | base24 | base40 |
|---:|---:|---:|
| 1 | 1.288591 | 1.288374 |
| 100 | 0.656497 | 0.565832 |
| 200 | 0.375106 | 0.334641 |
| 300 | 0.324003 | 0.295067 |
| 400 | 0.312640 | 0.285278 |

base40相对base24最终mixed score下降`0.027362`，即约`8.75%`。两条曲线均连续下降且best epoch均为400；
base40从约epoch20后稳定低于base24，没有数值发散。该结果是固定validation去噪目标的拟合改善，不单独等同于生成质量改善。

两边均完成相同10例、相同DDIM100/CFG1.0/FP32和相同采样seed的oracle/end-to-end audit：

```text
base24 audit status = NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW, 21/21 checks, flags=[]
base40 audit status = NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW, 21/21 checks, flags=[]
```

关键容量对照：

| metric | base24 | base40 | 判读 |
|---|---:|---:|---|
| Q max abs | 5.551e-7 | 4.545e-7 | 均远低于1e-5 |
| oracle/e2e manifold fraction | 1.0 / 1.0 | 1.0 / 1.0 | 均PASS |
| within-condition diversity | 0.889448 | 0.835494 | 略降但远在[0.0673,2.2403]内 |
| lesion response median | 8.24618 | 7.98035 | 略降但远高于1.05 |
| e2e gradient gap to true-full | 0.000973 | 0.000249 | base40更接近真实全分辨率 |
| e2e support MAE median | 0.259998 | 0.257647 | base40小幅改善 |
| e2e support Dice median | 0.622774 | 0.624335 | base40小幅改善 |
| own-vs-shifted MAE margin | 0.065521 | 0.065883 | base40小幅改善 |

逐病例统计中，base40在support MAE、support Dice及gradient-to-true-full gap上均有`7/10`病例改善；
condition response ratio有`4/10`上升但总体中位数仍强。个别病例的response ratio变化较大，说明该指标受稀疏
lesion support影响，不能据此单独选模型。

本地已运行受控比较器并生成：

```text
evaluation/step16c_stage2_capacity_bc24_vs_bc40_seed20260726/
  STAGE2_CAPACITY_ABLATION.json
  STAGE2_CAPACITY_ABLATION.md
  capacity_ablation_metrics.csv
  training_curve_comparison.png
  capacity_axial.png
  capacity_coronal.png
  capacity_sagittal.png
```

比较JSON状态为`CONTROLLED_SINGLE_SEED_CAPACITY_ABLATION_REQUIRES_HUMAN_VISUAL_REVIEW`，确认唯一预期模型差异
是`base_channels 24 vs 40`，未计算随机生成到真实病例的paired误差，未自动宣布winner，test未使用。

Codex逐病例检查了10例轴位、冠状位和矢状位的oracle及end-to-end并排图。视觉结论：两种容量均保持连续脑轮廓
和可辨认内部结构；未见空脑、体积断裂、明显脑外高亮、棋盘格/条纹、结构塌缩或容量增加后出现的新系统性伪影。
base40与base24总体视觉差异较小，而非数量级跃升；base40纹理和梯度整体略更均衡、与true-full更接近，且没有以
明显过度锐化或多样性塌缩换取数值改善。结合21/21 numeric PASS，Codex视觉判定为`PASS`，支持继续使用预注册
base40主线。该判定不表示随机样本与真实病例像素配对，也不把单seed消融用于事后重选容量。

结果身份：

```text
capacity comparison JSON SHA256 = F750DAB6A6B54F2D24742E155226C85C6DB9B1E4D661E7D20C373A50674D3721
capacity axial SHA256           = 46C7DB3EA621CF1DCCD3251C817CBDF2A57D86822840168AF6B007FDCD9F00EB
capacity coronal SHA256         = C4A87B85E1FF5969A74C027740F3462CA77E686658E7CA4935E69A4D68F3FC5B
capacity sagittal SHA256        = 7D1C22812055D927A8FF6AF5E61DA4EFFC20DD819E70CC50205F87FFA4F5051F
```

当前尚未生成base40的正式`STAGE2_VISUAL_GATE.json`，因此第二seed还没有程序化授权。下一步只允许用户在服务器以
真实reviewer身份和上述完整视觉结论记录base40 seed20260726 PASS；记录文件复核通过后，才启动完全相同base40
配置的seed20260727。16例test、two-seed promotion和Step18仍锁定。

### 42.31 2026-07-24 base40 seed20260726正式视觉gate已PASS，授权第二seed

用户已在服务器执行正式Stage2视觉gate记录命令。终端截图显示生成的gate包含：

```text
training implementation:
  stage2_common_sha256          = 7CC3B4D29E5C46F7ECFE664DA51F911261729B958D5EA1F6007CA3FA7F7159AF
  train_stage2_residual_sha256  = B0BB0AFE37FFF82495889C11F342A1D2EEB1D9B6218B56ADFE0D75DE536C7362
validation implementation:
  sample_stage2_validation      = CF20E0B8339E7043DB911BFB9934F7166FB6270C598F8D5B6A4FE02AA12C5BB3
  audit_stage2_validation       = 37C56DECF977924FA48FB33400F7D44F0124D02E1009EAD280A8CB3A954951CE
stage2_seed_validated           = true
two_seed_promotion_required     = true
test_access_authorized          = false
test_used                       = false
next_authorized_stage           = second_stage2_seed_or_two_seed_promotion
```

这证明base40 seed20260726已经完成训练、固定validation sampling、21/21 numeric audit及正式人工视觉PASS，
程序化授权边界现在前进到第二个独立正式seed。它仍未授权test，也不能跳过第二seed直接把单seed结果当作最终模型。

当前本地尚未同步服务器上的：

```text
code/ultra/16c_multiscale_latent_diffusion/evaluation/
  step16c_stage2_qres64_bc40_seed20260726_val_gate/STAGE2_VISUAL_GATE.json
```

因此上述判定来自用户提供的服务器终端截图，关键布尔字段和实现哈希已目视核对，但本地文件SHA256尚未归档；
后续同步evaluation时必须把该JSON一并下载。

当前唯一下一训练任务：`base_channels=40, seed=20260727`，使用与seed20260726完全相同的400 epoch上限、
patience20、physical batch1、gradient accumulation4、有效batch4及全部冻结输入。完成训练后仍需独立sampling、
numeric audit和人工visual gate；只有两个base40 seed均PASS后才运行two-seed promotion。16例test和Step18继续锁定。

### 42.32 2026-07-24 当前完成度、end-to-end差距及后续改进边界

按“生成模型开发”和“完整科研主张”分开估计：核心生成链约完成`85%`；包含一次性test、正式合成集、Step18
多seed下游效用及论文统计在内的完整课题约完成`65%-70%`。这不是按文件数机械计算，而是按未完成阶段的科学
权重估计。当前已经证明高分辨率Autoencoder、Stage1、OOF链和一个Stage2 base40 seed可行；尚未证明第二seed
复现性、16例test外推、合成数据是否提高真实test分割，以及最终统计不确定性。

当前`end-to-end + Qres`与某一真实原图存在差距是模型合同的预期，而不能直接解释为失败：

```text
condition + random noise -> Stage1 generated low16
generated low16 + condition + new random noise -> Stage2 generated Q-residual64
parent latent = U(generated low16) + generated Q-residual64
decoded image = frozen Step14D decoder(parent latent)
```

Stage1和Stage2都在抽样条件分布，不是在预测该真实病例的配对latent。相同病灶/解剖条件可对应许多合理MRI，
现有条件也不携带能唯一确定某位受试者脑沟、脑室、局部纹理和噪声实现的全部信息。更关键的是Q合同严格满足
`D(residual)=0`及`D(parent)=low`：Stage2只能补每个4x4x4 latent块内零均值的高频，不能修正Stage1已经生成的
低频脑形、块均值或全局强度。因此oracle使用真实low时更接近原病例，而end-to-end使用随机generated low时全局
结构自然不同。最后还叠加了Autoencoder非零重建误差、仅56例训练数据的高维估计不确定性及v-MSE/正则化对
个体偶然高频的平均化。DDIM步数或继续增大base channels不能恢复条件中本来没有的信息。

目标必须分开：若目标是“给定弱条件生成新的、合理且可控的新生儿HIE MRI并用于训练增强”，当前结果已支持可行性，
但最终成功仍必须由second seed、一次性test和Step18真实test效用证明。若目标是“从这些弱条件精确重建同一个原病例”，
当前任务定义从理论上就做不到；那需要输入该病例的图像/高分辨率结构或改成paired image-to-image reconstruction，
而不再是de novo生成。

仍可改进，但不得在当前正式主线看过validation后直接修改。优先级如下：

1. 最大潜在收益是把`low16 -> Qres64`改为严格正交的`low16 -> intermediate32 -> residual64`三级生成，或提高
   Stage1低频空间分辨率，使中尺度脑室/脑沟不再全部由16立方格决定；这需要重训Stage1、五折OOF和Stage2，是新分支。
2. 增加多尺度空间条件，如更高分辨率brain/lesion mask、signed distance、区域/脑室条件和scanner/acquisition信息，
   降低条件分布的不确定性；若追求病例保持，则必须显式输入病例特异结构。
3. 在全局生成保持不变时增加条件patch refinement或正交wavelet band diffusion，集中学习局部纹理/病灶边界；必须
   检查patch接缝、全局一致性和小数据过拟合。
4. 可预注册频谱、gradient、boundary或医学特征一致性目标作为消融，但不应直接引入高权重GAN损失；56例3D数据下
   对抗训练容易产生锐利但不真实的纹理。
5. 最有效的根本改进仍是增加真实训练数据或进行相关MRI自监督预训练。单纯把base40继续扩大到48/64、增加DDIM
   步数或挑最好看的随机seed，预计收益小且会增加选择偏差。

当前决定：先完成冻结的base40双seed、promotion、一次性test、正式训练增强集和Step18。若下游效用不足或论文需要
进一步方法创新，再把三级多尺度/丰富条件作为独立探索分支；不得用该分支回头污染当前一次性test结论。

### 42.33 2026-07-24 外部dHCP/FeTA数据现状与增强分支总体路线

用户确认`data-new`同时包含BONBID-HIE、dHCP和FeTA。本地只读盘点：

| dataset | cases | image type | annotation | processed organization |
|---|---:|---|---|---|
| BONBID_HIE | 82 | ADC | 82例lesion mask | `images/` + `lesion_masks/` |
| dHCP | 378 | T2w | 378例tissue mask，group=normal | `images/` + `tissue_masks/` |
| FeTA | 80 | T2w fetal | 80例tissue mask | `images/` + `tissue_masks/` |

总计540例图像；`data-new`下共1084个文件。三套数据已分目录，预处理QC显示当前工作副本为
`128x128x128, 1 mm`网格。metadata同时保留原始shape/spacing：dHCP典型原始为`290x290x203,
0.5 mm`，FeTA典型约`256^3, 0.47-0.55 mm`，BONBID ADC原始分辨率高度异质，且不少病例z向层厚
为2-6 mm。因此把所有数据直接插值到256立方不会创造BONBID ADC缺失的真实z向细节。

两个合同问题必须在任何外部预训练代码前修复：

1. dHCP `metadata.csv`当前路径写为`data-new/normal/dHCP/...`，而实际目录是`data-new/dHCP/...`；
2. BONBID metadata仍含旧`78 train / 4 val`列，增强分支不得使用该列，必须继续绑定当前规范
   `56/10/16` subject manifest，保持16例test封存。

核心科学判断：BONBID为ADC病理目标，dHCP/FeTA为T2w解剖辅助，不能直接作为同一强度/纹理分布混合训练。
外部数据最可靠的价值是tissue/brain形态、年龄相关解剖和自监督表示；ADC decoder、病灶外观和病灶条件响应
仍必须由BONBID train病例学习。FeTA还是胎儿域，必须有dataset/age/domain条件或独立分支，避免负迁移。

增强路线独立于当前冻结主线，建议新建后续Stage19类分支，按以下顺序：

```text
Phase 0  三数据集路径/affine/orientation/spacing/mask/重复哈希和年龄/模态审计
Phase 1  固定各数据集subject-level train/validation；BONBID继续56/10/16且test锁定
Phase 2  在当前128^3网格做tissue-mask/brain-shape解剖预训练，先隔离“更多数据”的收益
Phase 3  构建共享anatomy bottleneck + dataset/modality-specific input stem/decoder
Phase 4  BONBID 56 train上进行ADC与lesion-aware微调；外部T2不得主导ADC强度目标
Phase 5  对比low16->Qres64与low32/intermediate64->high residual的受控多尺度消融
Phase 6  只有确认存在真实原生高分辨率信息后，再评估192/256或各向异性高分辨率refiner
Phase 7  独立external/BONBID validation、条件响应、近复制、频谱/结构和三视图gate
Phase 8  与当前冻结Step16C主线公平比较，并最终以真实test和Step18下游效用判断
```

必须把两个假设分开：A为“同分辨率下外部解剖预训练是否有效”，B为“同数据合同下提高中间/输出分辨率是否
有效”。不要在首个实验同时增加数据、分辨率和网络容量，否则无法归因。理论上优先执行A，再执行low32/三级
多尺度B；直接全体素256立方diffusion或完全无压缩不是第一选择。当前Stage2 seed20260727及后续一次性test
仍按冻结主线继续，增强分支不得回头改变或覆盖其结果。

### 42.34 2026-07-24 最终任务目标进一步澄清

用户明确课题不是只生成病灶病例，而是面向早产儿脑 MRI 的正常/病灶双状态生成：

```text
lesion_state=0 -> 生成无病灶的早产儿脑 MRI
lesion_state=1 -> 生成有病灶的早产儿脑 MRI，并进一步控制病灶位置、范围、数量或严重度
```

最终模型必须显式分离 development/age、anatomy/tissue、lesion state/geometry、modality、dataset/scanner domain 和随机个体差异。不能把 BONBID 全部标记为 lesion=1、把 dHCP/FeTA 全部标记为 lesion=0 后直接混训，因为这会把病灶状态与 ADC/T2w 模态及数据来源完全混杂。dHCP/FeTA 当前只授权用于正常发育解剖和自监督/组织表征；ADC decoder、病灶 ADC 外观和病灶条件响应仍由 BONBID train 学习。

现有数据仍存在一条必须如实写入论文的边界：BONBID 82 例均带病灶且为 ADC，dHCP/FeTA 为 T2w。若要严格证明同一目标 ADC 域内的 `lesion_state=0/1` 切换，最好补充同协议无病灶 ADC 对照；否则只能把“正常早产儿/新生儿解剖生成”和“ADC 病灶条件生成”作为相关但分开的子任务验证，不能用跨模态数据替代同域正常对照。

### 42.35 2026-07-24 Step19 外部解剖预训练 Phase A 代码已完成

已新建完全独立、不会覆盖 Step14D/Step16C 主线的目录：

```text
code/ultra/19_external_anatomy_pretraining/
```

本阶段只检验“固定 128^3 时外部解剖预训练是否有效”，不同时改变数据量、分辨率和模型容量。实现包括：

```text
scripts/audit_external_datasets.py       三数据集NIfTI/网格/路径/标签/哈希/泄漏审计并生成canonical manifest
scripts/common.py                        Python3.9兼容的数据、模型、损失和test隔离合同
scripts/train_transfer.py                外部T2解剖预训练及BONBID scratch/transfer受控微调
scripts/evaluate_transfer_ablation.py    10例validation逐病例配对指标、bootstrap CI和三视图证据
scripts/record_transfer_gate.py          绑定数值JSON与图像哈希的人工视觉gate
scripts/promote_transfer_two_seeds.py    双微调seed预注册promotion
run_19_audit.sh                          数据审计入口
run_19_pretrain.sh                       外部预训练入口
run_19_finetune.sh                       scratch/transfer微调入口
run_19_evaluate.sh                       配对评估入口
README_ZH.md                             完整服务器运行顺序和命令
```

模型合同为 domain-specific image stem/head + shared anatomical encoder/bottleneck/decoder。dHCP和FeTA只监督各自T2w重建及共同二值anatomical support；外部T2从不作为ADC强度目标。BONBID微调两臂结构、损失和优化器参数完全一致，仅初始化不同。代码硬拒绝任何 `test` split 进入预训练、微调或Phase A评估。

本地代码验收已完成：

```text
Python py_compile: PASS
小张量模型forward/backward与全部loss: PASS
真实NIfTI Dataset加载: PASS
540例完整结构审计（hash-mode=none，代码验收）: PASS
540例全文件SHA256审计（hash-mode=full，本地副本）: PASS
  BONBID_HIE = 56 train / 10 val / 16 test
  dHCP       = 340 train / 38 val
  FeTA       = 72 train / 8 val
  BONBID test use_for_pretraining = 0
  BONBID test use_for_finetune    = 0
  exact duplicate image hash groups = 0
  errors = []
```

本地验收文件位于：

```text
code/ultra/19_external_anatomy_pretraining/audit/step19_contract_local_codecheck/
code/ultra/19_external_anatomy_pretraining/audit/step19_contract_full_local/
```

`step19_contract_full_local` 已计算本地下载副本全部图像和mask的SHA256，manifest SHA256为 `617DD8BEF07D7D62B3A080A4684CEA21F346F98B5E2A23F1BB4B9CC57F3293C1`，未发现精确重复图像。它仍不替代服务器正式审计：服务器第一步必须按README使用 `HASH_MODE=full` 生成 `step19_contract_v1`；只有服务器 `dataset_contract.json` 为 `PASS` 且 `errors=[]` 才能运行smoke和正式训练。若服务器manifest哈希不同，先检查数据文件或代码版本，不得直接忽略。

当前正在运行的冻结主线任务仍是 Step16C Stage2 `base_channels=40, seed=20260727`。其训练完成后还必须依次完成：训练合同/history/checkpoint/NaN与test隔离检查；固定validation采样；独立numeric audit；10例三视图人工gate；Stage2双seed promotion；注册一次性final-test协议；16例test一次性生成与审计；只从56例train生成正式合成训练集；图像/标签一致性、近复制和provenance QC；重跑Step18多seed下游分割；病例级统计、置信区间与论文整理。promotion前不得访问test。

Step19可以在主线结束后启动，但它是独立增强假设，不会使已经完成的Step14D/Step16C无效，也不能回头改变主线一次性test合同。每次得到新的Step19 audit/training/evaluation/promotion结果后，都要把JSON和三视图同步回本地并继续更新本交接文档。

### 42.36 2026-07-25 Step16C Stage2 base40第二正式seed训练完成

已检查本地同步目录：

```text
code/ultra/16c_multiscale_latent_diffusion/outputs/
  step16c_stage2_qres64_bc40_seed20260727/
```

训练结果：

```text
status                              = TRAINING_COMPLETE_REQUIRES_ORACLE_AND_END_TO_END_GATES
epochs_completed                    = 400
best_epoch                          = 400
best_fixed_mixed_selection_score    = 0.28234114330261945
best_checkpoint_sha256              = D9CC521F229B42DB390A79DACCEFB26E35EFC24DE0171EF73812D91F9104C7FD
test_used                           = false
generation_quality_not_yet_established = true
```

`best.pt`、`latest.pt`和`epoch_0400.pt`均为完整约192 MB文件，三者SHA256完全一致，并与`training_summary.json`登记值一致。checkpoint内部：`epoch=400`、`best_epoch=400`、history长度400、模型权重和EMA权重全部有限，全部3405个history数值均为有限值，无NaN/Inf。模型参数为Stage2ResidualUNet、`base_channels=40`、约1200万参数；physical/effective batch为1/4；输入仍是冻结的56 train和10 validation；test访问未授权且未使用。

与第一正式seed20260726逐字段比较，除`training.seed`从20260726变为20260727外，模型配置、训练合同、输入哈希、实现哈希和validation合同完全一致。两个seed固定mixed score为：

```text
seed20260726 = 0.28527840580791236
seed20260727 = 0.28234114330261945
第二seed相对降低约1.03%（该指标越低越好）
```

第二seed最后一次validation组成：

```text
fixed oracle projected-v MSE        = 0.27567376419901846
fixed generated-low projected-v MSE = 0.28900852240622044
fixed mixed selection score         = 0.28234114330261945
```

validation score从epoch1的1.288357平滑下降到epoch400的0.282341；最后10个epoch仍有小幅改善且学习率已降到`5e-6`。由于400 epoch是预注册上限，不能在看过validation后只为该seed事后延长训练；当前best checkpoint可直接进入固定采样。

本地同步存在一个非模型质量问题：

```text
checkpoints/epoch_0100.pt = 0 bytes
checkpoints/epoch_0200.pt = 0 bytes
```

训练代码使用原子保存，第一seed对应中间checkpoint也完整，因此这更符合下载/同步不完整，而不是训练时写坏。它不影响下一步，因为正式评估使用已验证完整的`best.pt`；但为完整归档，建议从服务器重新下载这两个中间checkpoint，或在服务器先核对`ls -lh`和SHA256。不得用0字节文件做恢复或复现。

当前科学状态只是“第二seed训练完成”，还不是Stage2 PASS。下一步严格顺序为：固定DDIM100/CFG1.0 validation采样；独立numeric audit；人工检查10例oracle与end-to-end三视图；记录正式`STAGE2_VISUAL_GATE.json`。只有第二seed gate PASS后才运行双seed promotion；当前仍禁止test和Step18。

### 42.37 2026-07-25 Step16C Stage2第二seed固定validation采样完成

已检查：

```text
code/ultra/16c_multiscale_latent_diffusion/samples/
  step16c_stage2_qres64_bc40_seed20260727_val_ddim100_g1p0/
```

采样摘要：

```text
status                       = VALIDATION_SAMPLES_REQUIRE_ORACLE_AND_END_TO_END_AUDIT
subject_count                = 10
oracle_samples_per_subject   = 2
end_to_end_samples_per_subject = 4
counterfactual_samples_per_subject = 1
ddim_steps                   = 100
guidance_scale               = 1.0
precision                    = fp32
sampler                      = deterministic_projected_ddim_v_eta0
checkpoint_sha256            = D9CC521F229B42DB390A79DACCEFB26E35EFC24DE0171EF73812D91F9104C7FD
sample_payload_sha256        = 309DF391BFECDCA43963505AA2D1AFB34CB1B9D5D4B7B46B76B777265C010371
q_constraint_max_abs         = 4.954636096954346e-07
test_used                    = false
```

10例受试者严格等于冻结validation：`014, 101, 109, 178, 234, 290, 336, 373, 440, 447`，metadata中全部`split=val`。oracle seeds为`20260901/20260902`；end-to-end seeds为`20260901..20260904`。四个end-to-end low来源分别绑定Stage1训练seed20260724和20260725的前两个固定样本，没有事后挑选。

payload结构和数值检查通过：

```text
oracle_true_low             = [10,2,16,16,16]
oracle_generated_residual   = [10,2,2,64,64,64]
e2e_generated_low           = [10,4,2,16,16,16]
e2e_generated_residual      = [10,4,2,64,64,64]
e2e_lesion_null_residual    = [10,2,64,64,64]
conditions_64               = [10,3,64,64,64]
all tensors finite          = true
```

重新计算三个残差集合的`D(residual)`最大绝对值分别为`3.9861e-7`、`4.9546e-7`和`4.0233e-7`，全部小于代数合同阈值`1e-6`。payload输入证据哈希与checkpoint完全一致；当前`sample_stage2_validation.py`、`stage2_common.py`和`train_stage2_residual.py` SHA256均与payload登记值一致。payload文件实测SHA256与`sampling_summary.json`相符，未发现损坏或错绑checkpoint。

科学边界保持不变：随机生成样本不能当成对每个真实validation病例的paired预测，因此不得用随机生成到真实图像的MAE/PSNR/SSIM宣称病例级重建。当前只证明固定采样证据完整且满足Q约束，不证明oracle或end-to-end视觉质量PASS。

下一步已授权独立Stage2 validation audit。audit必须生成`stage2_audit_summary.json`、condition/decoded metrics及三张三视图；只有`STAGE2_AUDIT_STATUS.txt`为`NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW`后，才能进行人工逐病例判断。当前仍禁止记录visual PASS、运行双seed promotion、访问test或进入Step18。

### 42.38 2026-07-25 Step16C Stage2第二seed numeric audit与Codex三视图复核PASS

已检查：

```text
code/ultra/16c_multiscale_latent_diffusion/evaluation/
  step16c_stage2_qres64_bc40_seed20260727_val_gate/
```

Numeric audit状态：

```text
NUMERIC_PASS_REQUIRES_STAGE2_VISUAL_REVIEW
flags = []
checks = 21/21 true
test_used = false
random generated-to-real paired error computed = false
```

关键数值：

```text
Q residual D max abs                         = 4.954636096954346e-07
oracle/end-to-end manifold fraction          = 1.0 / 1.0
minimum generated NN-to-train                = 1.185919165611267
within-condition end-to-end diversity median = 0.843489408493042
registered diversity interval                = [0.0672637820, 2.2402807474]
condition response ratio median               = 7.904812335968018
condition response fraction > 1               = 0.800000011920929
true-full/low/oracle/e2e gradient median       = 0.026286 / 0.014817 / 0.027190 / 0.026927
oracle/end-to-end support MAE median           = 0.239213 / 0.259716
end-to-end support soft Dice median            = 0.624999
end-to-end own/shifted support MAE mean         = 0.255530 / 0.321380
```

Condition response 10例中8例病灶区响应大于非病灶support区；109和234比值分别约0.720和0.963，但预注册总体中位数和多数比例门限均通过，未进行事后病例剔除。所有manifold、近复制、多样性、归一化统计、Q约束、low保持、梯度恢复、support校准、validation-only和test隔离检查均PASS。

Codex已逐例查看轴位、冠状位、矢状位三张完整montage。10例oracle和end-to-end结果均保持连续脑轮廓和跨视图一致的总体形态；oracle稳定恢复low-only缺失的边界、脑室/深部结构与高频纹理；end-to-end分支均从块状generated-low恢复到连续可辨认脑结构。未见空脑、体积断裂、明显脑外高亮、棋盘格/条纹、严重结构塌缩或第二seed特有的系统性伪影。109、178和336的end-to-end局部纹理更弥散、局部解剖较粗糙，但仍处于预注册manifold/梯度/support范围内，三视图保持连续，判断为生成不确定性和当前low16瓶颈的剩余风险，而非gate失败。

与seed20260726一致性对照：

```text
metric                         seed20260726    seed20260727
condition response median       7.980350        7.904812
condition fraction > 1          0.800000        0.800000
end-to-end gradient             0.026535        0.026927
end-to-end support MAE          0.257647        0.259716
end-to-end support Dice         0.624335        0.624999
end-to-end diversity            0.835494        0.843489
end-to-end manifold fraction    1.0             1.0
```

两个seed视觉与数值行为高度一致，没有第二seed复现失败。Codex结论：支持对seed20260727记录正式`PASS`。当前本地尚无`STAGE2_VISUAL_GATE.json`，因此程序化状态仍是“等待用户以真实reviewer身份记录gate”。建议NOTE必须同时写入21/21 numeric PASS、三视图无系统性伪影、109/178/336剩余纹理风险以及随机生成不能解释为真实病例paired重建。

正式gate生成并复核哈希后，才授权运行`run_stage2_promote_two_seeds.sh`。即使双seed promotion成功，仍然`test_access_authorized=false`；下一步必须先设计并冻结一次性final-test协议，不能直接访问test或进入Step18。

### 42.39 2026-07-25 Step16C Stage2第二seed正式视觉gate已归档

服务器生成并同步回本地的正式文件：

```text
code/ultra/16c_multiscale_latent_diffusion/evaluation/
  step16c_stage2_qres64_bc40_seed20260727_val_gate/STAGE2_VISUAL_GATE.json
```

复核结果：

```text
gate                     = step16c_stage2_oracle_and_end_to_end_visual
status                   = PASS
manual_decision          = true
reviewer                 = jackey+Codex
training_seed            = 20260727
selection_score          = 0.28234114330261945
stage2_seed_validated    = true
two_seed_promotion_required = true
test_access_authorized   = false
test_used                = false
STAGE2_VISUAL_GATE SHA256 = 55B80E9AE18E1ED976F175D9896252D887FFD70AD1C0F18CFABFC33F848370BB
```

Gate登记的以下哈希均与本地实测一致：checkpoint `D9CC...C7FD`、sample payload `309D...371`、audit summary `BC11...F6E8`、sagittal `6453...1BE`、coronal `D133...735`、axial `8489...C68`。NOTE完整保留了21/21 numeric PASS、三视图无系统性伪影、109/178/336局部纹理风险以及随机生成不能解释为真实病例paired重建的限制。文件没有越权开放test。

现两个正式Stage2 gate均为PASS：

```text
seed20260726 score = 0.28527840580791236
seed20260727 score = 0.28234114330261945
```

两个gate的冻结输入证据、训练实现哈希及validation采样/审计实现哈希完全一致，且绑定两个独立checkpoint，满足`promote_stage2_two_seeds.py`的预注册输入条件。现已授权运行`run_stage2_promote_two_seeds.sh`；按“两个独立PASS seed中选择较低固定mixed validation denoising score”的规则，预期选择seed20260727。

Promotion只是完成Stage2 validation并冻结候选模型，不授权test。预期输出仍必须为`final_test_protocol_registration_required=true`、`test_access_authorized=false`，下一步是单独设计和注册不可变的一次性final-test协议。

### 42.40 2026-07-25 Step16C Stage2双seed promotion正式PASS

已检查并复核：

```text
code/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE2_TWO_SEED_PROMOTION.json
```

Promotion结果：

```text
gate                                  = step16c_stage2_two_seed_promotion
status                                = PASS
training_seeds                        = [20260726, 20260727]
selection_scores                      = [0.28527840580791236, 0.28234114330261945]
selection_rule                        = 两个独立视觉PASS seed中选择较低的预注册mixed validation denoising score
selected_training_seed                = 20260727
selected_checkpoint_sha256            = D9CC521F229B42DB390A79DACCEFB26E35EFC24DE0171EF73812D91F9104C7FD
selected_sample_payload_sha256        = 309DF391BFECDCA43963505AA2D1AFB34CB1B9D5D4B7B46B76B777265C010371
selected_audit_summary_sha256         = BC11D4E1AF6751ED26C591844EF754ED5CA7807D4A21037EF84B9FE0A703F6E8
stage2_validation_complete            = true
final_test_protocol_registration_required = true
test_access_authorized                = false
test_used                             = false
next_authorized_stage                 = freeze_thresholds_and_register_one_time_final_test_protocol
promotion SHA256                      = 813D9D6BB2C9D36797EFB24D558A0C38D4005F03E4CC0E2B5B4640A515B9670F
```

Promotion登记的两个gate SHA256分别为`65153C2F...122C`和`55B80E9A...70BB`，与本地两个`STAGE2_VISUAL_GATE.json`实测完全一致；两个checkpoint独立，冻结输入证据、训练实现和validation实现相同。选择seed20260727严格来自预注册较低score规则，不是看test或人工挑图后的选择。第二seed相对第一seedscore降低约1.03%。

至此Step16C Stage2 validation主线完成，正式候选为`base_channels=40, seed=20260727`。但这不等于完整课题完成，也没有解锁test。当前仓库检查显示尚无专用的一次性final-test协议注册、test采样、test numeric audit和test视觉gate入口；现有`sample_stage2_validation.py`与`audit_stage2_validation.py`被固定为validation-only，禁止通过手工改split或复用validation入口读取test。

下一开发任务必须先实现独立且不可变的final-test协议代码，至少包含：

```text
1. register_stage2_final_test_protocol.py
   - 绑定promotion SHA256、selected checkpoint、16例test subject manifest哈希
   - 冻结DDIM100、CFG1.0、FP32、sample seeds、每例样本数量和所有数值/视觉门限
   - 声明只允许一次正式test运行，禁止从test返回调参
2. sample_stage2_final_test.py
   - 只接受已注册协议及选中checkpoint
   - 一次性生成16例test oracle/end-to-end/lesion-null证据并写完整provenance
3. audit_stage2_final_test.py
   - 使用注册前冻结的门限，输出test numeric audit、近复制/多样性/条件响应/support/梯度与三视图
   - 不计算随机生成到真实test病例的paired MAE/PSNR/SSIM
4. record_stage2_final_test_gate.py
   - 绑定协议、payload、numeric audit和三视图哈希
   - 只记录最终外推结论，不允许修改模型、采样器或阈值
5. Bash入口与中文README
```

在这些代码生成、静态检查、非test dry-run和协议JSON人工复核完成前，16例test继续物理和程序化锁定。当前不能运行Step18，也不能启动正式合成训练集导出。

### 42.41 2026-07-25 Step16C 一次性 final-test 代码与协议入口完成

已在独立入口中实现完整的一次性最终测试链，不复用或修改 validation-only 脚本：

```text
code/ultra/16c_multiscale_latent_diffusion/scripts/
  final_test_common.py
  register_stage2_final_test_protocol.py
  sample_stage2_final_test.py
  audit_stage2_final_test.py
  record_stage2_final_test_gate.py

code/ultra/16c_multiscale_latent_diffusion/
  run_stage2_final_test_register.sh
  run_stage2_final_test_sample.sh
  run_stage2_final_test_audit.sh
  run_stage2_final_test_record_gate.sh
  FINAL_TEST_README_ZH.md
```

科学合同如下：

```text
Stage1 checkpoints = seed20260724 + seed20260725 两个正式 PASS checkpoint
Stage2 checkpoint  = base_channels40, seed20260727 晋级 checkpoint
Stage1             = DDIM100, CFG1.5, FP32, 4 个固定新 test seed
Stage2             = DDIM100, CFG1.0, FP32
oracle             = 每病例 2 个 residual
end-to-end         = 每病例 4 个 generated-low + residual
counterfactual     = 每病例 1 个 lesion-null residual
test subjects      = 固定 16 例
```

协议注册只读取 `reencoded_latent_metadata.csv` 和 canonical split CSV，不打开 82 例 latent PT，也不读取 test MRI/掩膜。协议会冻结 Stage1/Stage2 promotion、三个 diffusion checkpoint、autoencoder、16 例 manifest、实现文件 SHA256、输出路径、采样参数和 validation 预注册阈值。注册成功前 `test_used=false`；只有一次性采样脚本完成所有模型/哈希预检并写入 `EXECUTION_STARTED.json` 后才开始读取 test latent 和 NIfTI。

采样脚本随后严格使用 56-train 已拟合的 parent/low/residual normalization，构造 test 的 `D(normalized parent)`、`Q(normalized parent)`、`conditions_16` 和 `conditions_64`。任一已登记输出目录非空、协议/manifest/checkpoint/实现哈希改变或已有回执时均拒绝运行。测试访问已经开始后，即使进程失败或门控 FAIL，也禁止删除目录、修改参数或重跑。

最终 numeric audit 只使用注册前冻结的 validation 阈值，包括 Q/low preservation、manifold fraction、near-copy floor、diversity interval、normalized moments、condition response、gradient interval、support MAE 和 own-vs-shifted support。明确禁止将随机生成样本与同一行真实 test 病例计算或报告 paired MAE/PSNR/SSIM。真实 test reconstruction 只作为三视图视觉参考，不作为随机样本的配对生成目标。

本地已经完成五个新增 Python 文件的 `py_compile` 和 `mypy`（0 issues），并完成不接触 test 内容的协议注册 dry-run：promotion/checkpoint/autoencoder/训练载荷哈希均匹配，82行元数据与canonical split一致，manifest精确得到16例test，协议可被后续入口重新验证，重复注册会被拒绝。dry-run只读取元数据和既有验证证据，没有打开 `reencoded_latents.pt` 或任何 NIfTI。本地正式 `final_test/` 仍未生成，尚未正式注册协议，尚未访问 16 例 test。下一步必须在服务器原环境按以下顺序执行，任何一步不得跳过：

```bash
cd ~/Projects/Generation\ Learning
conda activate infants

bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_final_test_register.sh

DEVICE=cuda SAMPLE_BATCH_SIZE=1 DATA_ROOT=data-new \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_final_test_sample.sh

DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_final_test_audit.sh

# 逐病例检查三张 montage 后，按真实结论填写 PASS 或 FAIL：
DECISION=PASS REVIEWER="Jackey" NOTE="至少80个字符的三视图逐病例人工审阅结论" \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_final_test_record_gate.sh
```

详细检查点和失败处理规则见 `code/ultra/16c_multiscale_latent_diffusion/FINAL_TEST_README_ZH.md`。当前只授权先运行 protocol registration；注册结果应先同步回本地复核，确认 `test_used_at_registration=false`、16例 manifest 和全部哈希无误后，再执行唯一一次采样。

### 42.42 2026-07-25 Step16C 一次性 final test numeric PASS 与三视图复核

正式一次性测试已完成协议注册、唯一一次采样和独立审计：

```text
protocol SHA256       = C822A1463A70202059BDADB0147122325BE211DE5D5CE75BA973AF7F9ECD9C06
sample payload SHA256 = 1E9F2DD069262E60CA3AD86ECC53735B2EBEA1915C4D3A996E3A5C098CE79D52
subject_count         = 16
test_used             = true
rerun_authorized      = false
audit status          = NUMERIC_PASS_REQUIRES_FINAL_VISUAL_REVIEW
flags                 = []
checks                = 19/19 true
```

协议、manifest、`EXECUTION_STARTED.json`、payload、receipt和三张montage的实测SHA256均与回执/audit summary完全一致。独立加载payload确认八组张量形状正确、全部finite、16例subject顺序与注册manifest一致；重新计算Q误差为`4.544854164123535e-07`，与payload登记值一致。

冻结门控的主要结果：

```text
Q residual D max abs                         = 4.544854164123535e-07
oracle/end-to-end low preservation max abs  = 1.1920928955078125e-06 / 1.1920928955078125e-06
oracle/end-to-end manifold fraction          = 1.0 / 1.0
minimum generated NN-to-train                = 1.1637407541275024
memorization floor                           = 0.02514990568161011
end-to-end diversity median                  = 0.7692468762397766
registered diversity interval                = [0.06726378202438354, 2.2402807474136353]
condition response eligible cases            = 16/16
condition response ratio median              = 8.522216796875
condition response fraction > 1              = 1.0
oracle/end-to-end gradient median            = 0.026017779484391212 / 0.02433725632727146
oracle/end-to-end support MAE median         = 0.20486164093017578 / 0.25077056884765625
end-to-end support soft Dice median          = 0.6085872054100037
end-to-end own/shifted support MAE mean       = 0.2517869770526886 / 0.3209749758243561
```

附加逐病例复核显示16/16病例的end-to-end support MAE均低于对应错位条件MAE；全部64个end-to-end样本的support MAE范围为`0.1138–0.3565`，均低于冻结上限`0.6082`；gradient范围为`0.0202–0.0311`，完整落在注册区间。病例306的lesion/nonlesion counterfactual ratio为`1.034`，是最接近1的边界病例，但仍保持正确方向；总体16/16均大于1，因此按注册规则PASS，未进行事后排除。

Codex已逐行查看16例轴位、冠状位和矢状位montage。Qres相对low-only稳定恢复边界与高频结构；oracle和end-to-end在三视图均保持连续脑轮廓与可识别内部结构，未见空脑、体积断裂、严重脑外泄漏、棋盘格/条纹或系统性结构坍缩。077、125、306、415、449存在局部纹理偏弥散或亮度较粗糙的剩余风险，但没有跨视图结构破坏，且其support、gradient、manifold和条件匹配指标均在冻结范围内。综合判断支持记录最终人工`PASS`。

当前目录尚无`STAGE2_FINAL_TEST_GATE.json`，所以程序化最终结论仍未完成。下一步只允许运行一次`run_stage2_final_test_record_gate.sh`记录真实人工结论；不得重跑sampling/audit或依据test修改模型、seed、阈值和采样器。PASS NOTE应同时记录19/19 numeric PASS、三视图无系统性伪影、上述局部纹理风险、病例306边界条件响应，以及随机生成不等价于真实病例paired重建。

### 42.43 2026-07-25 Step16C 一次性 final test 正式 PASS 并锁定

最终人工 gate 已生成并完成独立哈希复核：

```text
gate                         = step16c_stage2_one_time_final_test
status                       = PASS
manual_decision              = true
reviewer                     = Jackey+Codex
numeric_status               = NUMERIC_PASS_REQUIRES_FINAL_VISUAL_REVIEW
numeric_flags                = []
test_subject_count           = 16
test_access_authorized       = true
test_used                    = true
final_test_complete          = true
final_test_passed            = true
rerun_authorized             = false
test_driven_retuning_authorized = false
random paired metrics computed  = false
STAGE2_FINAL_TEST_GATE SHA256   = 76B09FE2809EFA22696AB89C232A6DA293AABD941944A43BA2DAC1BAE6547B51
```

Gate绑定的protocol SHA256为`C822A1463A70202059BDADB0147122325BE211DE5D5CE75BA973AF7F9ECD9C06`，audit summary SHA256为`C3CA1F533CA29CF9D0BFD40947CB7163EBECF2458CD929D7195FCF72EC6B882F`；sagittal/coronal/axial montage SHA256分别为`67044F91...ED48`、`7462FC9E...DB01`和`8A84994B...9416`，均与本地实测一致。NOTE实际为正确UTF-8中文；Windows PowerShell 5显示的乱码只是无BOM UTF-8解码方式，不是JSON内容损坏。

至此Step16C主线完成了Stage1双seed、cross-fit OOF、Stage2双seed、冻结模型选择、独立协议注册、唯一一次16例test采样、冻结数值审计和三视图人工门控，最终结论正式PASS。该test结果已经永久锁定；禁止删除或覆盖`final_test/`、禁止重跑sampling/audit、禁止依据test修改模型或阈值。

下一授权阶段是正式合成训练集导出与QC。生成条件和provenance只能来自固定56例train，validation/test不得作为生成源、条件源或筛选源；需要同时生成病灶条件样本和预先定义的lesion-null反事实样本，冻结sample seeds、checkpoint/代码哈希与manifest，并执行finite、Q约束、support/病灶一致性、近复制、多样性、三视图和人工QC。该合成集QC正式PASS后，才可进入Step18多seed下游分割增益实验。

### 42.44 2026-07-25 Step16D 正式合成集与 Step18 接入代码完成

已新建独立阶段：

```text
code/ultra/16d_formal_synthetic_export/
```

新增协议注册、正式生成、独立审计、人工 gate、Step18 manifest 构建和 Step18 主实验入口；完整运行说明见
`code/ultra/16d_formal_synthetic_export/README_ZH.md`。该阶段不会重训或选择生成模型，也不会再次读取
Step16C final-test 病例。协议只绑定 final PASS gate、两个晋级 Stage1 checkpoint、晋级 bc40 Stage2
checkpoint、c2-s64 autoencoder、固定 56-train/10-val payload 和 canonical 56/10/16 split。

正式生成设计为两个分支、两个变体：

```text
lesion-conditioned = 56 train sources x 2 promoted Stage1 checkpoints = 112
lesion-null        = 56 train sources x 2 promoted Stage1 checkpoints = 112
total              = 224
```

有病灶与 null 分支固定使用配对噪声；null 会同时清零 Stage1 和 Stage2 的 lesion fraction/presence
通道，而不是只清零高频残差条件。主 Step18 只允许使用 QC PASS 的 lesion-conditioned 样本；
lesion-null 只用于双状态生成证明和预设消融，不混入主分割增强组，避免改变阳性标签比例。

审计代码覆盖：finite、Q 子空间、low preservation、Stage1 low 与 Stage2 residual 的 train-nearest
copy 检查、train/validation-only manifold 阈值、两变体多样性、配对 lesion/null 条件响应、解剖
support、图像梯度/强度、NIfTI 几何、标签语义、56 个来源完整性，以及 3 平面 x 7 页的全量人工
montage。正式人工 PASS 前 `generated_qc.csv.qc_pass=0`；Step18 loader 会强制验证 formal gate、
sampling config SHA256、最终 QC SHA256、train-only provenance 和 56 个来源覆盖，任何一项变化均拒绝加载。

Step18 已增加独立 `step16c` 组，并保持旧组向后兼容。固定 balanced-cap 会先按 source 均衡选择，
再与 traditional、copy-paste、Step13 匹配合成样本数；当前预期各组为 28 个 synthetic train 样本。
不得依据 Step18 指标挑选变体。

本地已完成：全部新增 Python 文件 `py_compile`、真实 payload 的 56/10/0(test physically excluded)
协议注册 smoke test、三份 diffusion checkpoint 与 autoencoder 严格加载、以及 Step18 loader 的 7 项
单元测试。模型参数量加载结果为 Stage1 `9,644,066 x 2`、Stage2 `12,003,834`、autoencoder
`282,149`，冻结 checkpoint/实现合约均通过。尚未在本地或服务器运行 224 个正式样本生成；这不是实验
PASS 记录。

服务器下一步严格顺序：

```text
register protocol
-> generate 224 train-only samples
-> independent numeric audit
-> inspect all 21 montage pages
-> record one human PASS/FAIL
-> build fixed Step18 manifests
-> Step18 smoke
-> five groups x three seeds final Step18
```

当前主实验流程完成度约 `80%–85%`。Step14D 表征和 Step16C 生成模型已经完成并通过锁定 final test；
仍缺正式合成集的服务器 QC gate 和 Step18 真实 test 下游效用证明，因此暂时不能宣称合成数据已经显著
改善病灶分割。外部 dHCP/FeTA 增强分支仍是主线结论之后的独立扩展，不会使现有结果失效。

### 42.45 2026-07-25 Step16D 正式生成完成，首次 audit 被人工中断

服务器已经成功完成不可变协议注册和 224 个正式 train-only 样本生成。终端依次显示两个 Stage1
checkpoint 的 lesion/null 配对采样和两个 Stage2 变体的 lesion/null 配对采样全部完成，并写出：

```text
code/ultra/16d_formal_synthetic_export/outputs/step16d_formal_train56_v1
```

随后第一次独立 audit 已进入 montage 生成阶段；Pillow 输出的 `mode parameter is deprecated` 只是
弃用警告，不是运行失败。进程实际由终端中的 `^C` 触发 `KeyboardInterrupt`，因此只留下部分 montage。
第二次直接重跑被 `ensure_empty_directory` 正确阻止，因为预注册 audit 目录已非空。这不是 numeric FAIL，
当前尚无正式 audit summary、状态文件或人工 gate。

代码写入顺序已复核：逐样本数值计算完成后先生成全部 21 张 montage，之后才写 decoded metrics、
condition response、最终 QC、audit summary 和状态文件。因此在确认上述三个最终文件均不存在时，允许
只删除不完整的 audit 派生目录并重跑 audit；不得删除 protocol、正式 samples、sampling config、latent
payload 或 run receipt。完整保护命令已补入 Step16D `README_ZH.md`。重跑时不要再按 `Ctrl+C`，可在
另一个终端用 `find .../montages ... | wc -l` 监控 21 页进度。

### 42.46 2026-07-25 Step16D 正式 PASS、Step18 manifest 完成及 smoke 指令修正

服务器重跑独立 audit 后已完整生成全部 21 页三平面 montage，数值状态为
`NUMERIC_PASS_REQUIRES_VISUAL_REVIEW`、`flags=[]`，26/26 项冻结检查全部通过。共审计 224/224 个
train-only 样本，其中 lesion-conditioned 112 个、lesion-null 112 个，56 个训练来源全部覆盖，且没有
validation/test 来源进入生成或筛选。关键冻结结果如下：

```text
residual lesion/null manifold fraction = 1.0 / 1.0
low lesion/null manifold fraction      = 1.0 / 1.0
residual minimum NN-to-train           = 0.659494
low minimum NN-to-train                = 0.143301
lesion variant diversity median        = 0.783924
condition response median              = 14.081882
condition response fraction > 1        = 0.973214 (109/112)
lesion/null gradient median            = 0.026987 / 0.026803
lesion/null support MAE median         = 0.228483 / 0.226331
lesion/null support Dice median        = 0.669273 / 0.669477
```

三平面 21 页已全部人工复核，未见空脑、结构断裂、棋盘格/条纹、严重脑外泄漏或系统性塌缩。病例
105 variant1 的条件响应比为 0.524，病例 305 两个变体为 0.921/0.849；这是已记录的局部剩余风险，
但不违反预注册的全局门控，因为 109/112 对大于 1 且中位响应为 14.08。服务器已将唯一人工结论记录为
正式 `PASS`，并成功构建冻结 Step18 manifests：

```text
code/ultra/18_downstream_validation/datasets/step18_step16c_final
```

第一次 Step18 smoke 在训练开始前被合同校验拒绝，错误为
`Reference group is missing: real_only`。原因只是命令使用了 `EXPERIMENT_GROUPS=step16c`；Step18 runner
要求固定参考组 `real_only` 必须与待比较组同时存在。没有 checkpoint 或训练输出被写入，这不是 Step16D、
Step16C、manifest 或显存失败。正确 smoke 顺序为：

```bash
MANIFEST_RUN=step18_step16c_final \
RUN_NAME=step18_step16c_smoke \
EXPERIMENT_GROUPS=real_only,step16c \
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

Smoke 成功后才运行
`bash code/ultra/16d_formal_synthetic_export/run_step18_primary.sh`，完成 real_only、traditional、
copy_paste、step13、step16c 五组乘三个 seeds 的正式比较。主 Step18 仍只使用 lesion-conditioned 合成样本；
lesion-null 不进入病灶分割增强组。

本地 `generated_qc.csv` 仍是 gate 前旧副本，其 SHA256 为 `39C95D9E...`，而审计绑定的最终 SHA256 为
`D53597B8...`；本地也尚无服务器最终 `FORMAL_SYNTHETIC_GATE.json` 和 manifest 目录。后续必须从服务器
重新同步这三项，不能用本地旧 QC 代替正式证据。当前主线约完成 `85%–90%`；剩余核心工作是 Step18
正式训练、真实 test 病例级比较、置信区间/配对统计和论文结论。

### 42.47 2026-07-25 Step18 smoke 完整通过，正式五组三 seed 训练获准

服务器已完成 `step18_step16c_smoke` 的 `real_only` 与 `step16c` 两组训练和评估。实验合同为
`passed=true`、`errors=[]`，固定参考组为 `real_only`，held-out 行数为 26；合成训练计数为
`real_only=0`、`step16c=28`。两组分别使用冻结 manifest：

```text
real_only: train/val/test = 56/10/16
step16c:   train/val/test = 84/10/16，其中 synthetic train = 28
```

两组均按相同 `batch_size=4`、`base_channels=8`、`steps_per_epoch=64`、seed 20260718 完成 2 个 epoch。
训练 history 中 loss 和 validation Dice 均为有限值，均生成 `best.pt`、`evaluation_summary.json`、
16 例 `segmentation_metrics.csv`，最终 group/provenance/statistical 汇总也完整生成。Smoke 的用途仅是证明
数据读取、前反向传播、checkpoint 和评估链可执行；2 epoch 下 real_only Dice 0.22686、step16c Dice
0.21855 不能用于判断合成数据有效或无效，也不能据此调参。

Step18 正式五组乘三个 seeds 训练现已获准。使用独立正式 run name，避免与旧 `step18_primary_bs4`
结果混淆：

```bash
cd ~/Projects/Generation\ Learning
bash code/ultra/16d_formal_synthetic_export/run_step18_primary.sh
```

封装固定运行 `real_only,traditional,copy_paste,step13,step16c`，seeds 为
`20260718,20260719,20260720`，每次最多 200 epoch、patience 30，并以 `RESUME=1` 支持中断恢复。正式结果
写入 `outputs/step18_primary_step16c_final` 与 `evaluation/step18_primary_step16c_final`。运行期间不得依据
中间 test 指标终止某一组、改变参数或只重跑有利 seed；只有 15 次训练全部完成后才进行冻结比较。

### 42.48 2026-07-25 Step18 正式启动被缺失 Step13 合同阻止，构建代码已修复

运行正式封装时程序在任何训练开始前报错：

```text
Requested groups have no manifests: ['step13']
Available: ['copy_paste', 'real_only', 'step16c', 'traditional']
```

该错误不是 Step13 模型失败、Step16C 失败或显存问题。根因是 Step16D 的
`run_build_step18_manifests.sh` 只传入了新 Step16C sampling config，却漏传旧的冻结 Step13 正式基线
`datasets/generated/step18_train_conditions_final/sampling_config.json`。通用构建器对可选 Step13 输入返回
空集合，因此首版 `step18_step16c_final` 合法生成了四组；两组 smoke 未覆盖 Step13，未能提前发现该问题。

正式训练没有启动，也没有产生 `step18_primary_step16c_final` checkpoint，因此没有结果污染或 test 后调参。
本地代码现已完成三项修复：Step16D 构建入口固定传入 Step13 正式配置；通用 Bash 入口支持
`REQUIRED_GROUPS`；Python 构建器增加结构化必需组校验，并新增缺少 Step13 必须报错的单元测试。正式要求
固定为 `real_only,traditional,copy_paste,step13,step16c` 五组全部存在，四个增强组 synthetic count 必须
匹配。

服务器上传修正版代码后严格按以下顺序执行：

```bash
cd ~/Projects/Generation\ Learning

RUN_NAME=step18_step16c_final \
bash code/ultra/16d_formal_synthetic_export/run_build_step18_manifests.sh

cat code/ultra/18_downstream_validation/datasets/step18_step16c_final/build_summary.json
cat code/ultra/18_downstream_validation/datasets/step18_step16c_final/holdout/leakage_report.json
```

确认五组均存在、四个增强组均为 28 个 synthetic train、`passed=true` 且 `errors=[]` 后，运行新的五组
smoke：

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

只有五组 smoke 全部 `[done]` 后，才再次运行
`bash code/ultra/16d_formal_synthetic_export/run_step18_primary.sh`。此前 42.47 的正式训练授权已被本次
更完整的合同检查暂时撤回；修复属于正式训练前的数据清单完整性纠正，不改变冻结模型、split、seed、
训练预算或评价阈值。

### 42.49 2026-07-25 下载复核显示服务器仍生成四组 manifest

新下载的 `datasets/step18_step16c_final` 经结构化复核仍未通过五组合同。`build_summary.json` 和
`manifest_index.json` 只有 real_only、traditional、copy_paste、step16c，缺少 step13；对应计数为
56/84/84/84 个 train，三个现有增强组各有 28 个 synthetic train。泄漏报告本身为 `passed=true`、
`errors=[]`，但 `candidate_audit.step13.available=0`，因此不能把“无泄漏”误写成“完整五组可训练”。

本地冻结 Step13 源已再次确认完整：sampling config 和 QC CSV 均存在，`generated_mri` 为 56 张，
`qc_pass=56/56`。因此问题不是 Step13 数据丢失，而是服务器执行时仍使用旧版 Step16D wrapper、旧版通用
Bash wrapper 或旧版 Python 构建器；最新版必需组校验生效时，这种四组结果应直接非零退出，不会显示
构建完成。

服务器重跑前必须核对以下本地基准 SHA256：

```text
16d/run_build_step18_manifests.sh          5B12E493EEE343A304FE1E4CE1CA42287CD7F8E87FBE233C93935F729029D42F
18/run_build_step18_manifests.sh           08F26A4D6AE0C5EE08E3FB052E0609355BD488B1D32727CA27244B97FF8CAEC7
18/scripts/build_experiment_manifests.py   F2F7E9513A2AA34BE73633730D37B940C0DA2983ACBD87A2E3A0F73AF2415A4C
```

当前继续禁止五组 smoke 和正式训练。只有重新同步上述三文件、服务器 `sha256sum` 一致、重建结果出现
五个主组且 `candidate_audit.step13.available=56`、`matched_selected=28` 后，才恢复五组 smoke 授权。

### 42.50 2026-07-25 Step13 manifest 构建恢复，smoke 仅因目录名输入错误未启动

服务器同步三个最新版脚本后重新构建，泄漏审计现已显示 Step13 `available=56`、
`rejected_source_leakage=0`、`selected=56`、`matched_selected=28`；Step16C 为 `available=112`、
`selected=56`、`matched_selected=28`。Traditional、copy-paste、Step13、Step16C 四个增强组最终均匹配为
28 个 synthetic train，`matched_primary_synthetic_count=28` 且 `errors=[]`。此前缺失 Step13 的构建问题
已解决。

随后五组 smoke 没有开始，报错为找不到：

```text
datasets/step18_step16c_final-last/holdout/manifest_index.json
```

原因只是命令误写 `MANIFEST_RUN=step18_step16c_final-last`，而实际重建目录仍为
`step18_step16c_final`。这是路径输入错误，不是 manifest 内容、模型或 GPU 错误；没有写入 smoke
checkpoint。应使用 `MANIFEST_RUN=step18_step16c_final` 和独立
`RUN_NAME=step18_step16c_smoke_all5` 重新执行五组 smoke。

### 42.51 2026-07-25 Step18 完整五组 smoke PASS，正式主训练获准

`step18_step16c_smoke_all5` 已完成 real_only、traditional、copy_paste、step13、step16c 五组。实验合同
为 `passed=true`、`errors=[]`，固定 reference 为 real_only，held-out 为 26 行；synthetic train count 为
0/28/28/28/28。五组均读取 `step18_step16c_final` 下对应 manifest，训练合同一致为 2 epoch、batch 4、
base channels 8、每 epoch 64 steps、seed 20260718。

五组各自均有完整 epoch 1/2 history，所有 train loss、validation Dice 和学习率均为有限值；均生成有效
`best.pt`、16 例 test metrics、evaluation summary/report。五组 16 例 test subject 集严格一致，均为
56/10/16（real_only）或 84/10/16（四个增强组）。因此数据、训练、checkpoint、评估和汇总的全正式
比较链已经 smoke 验证通过。

2 epoch smoke Dice（0.22686/0.25405/0.20233/0.19686/0.21855）仅记录工程运行状态，不能用于模型、
阈值或组别选择。正式独立输出目录尚不存在，现授权执行一次冻结的五组 x 三 seed 主分析：

```bash
cd ~/Projects/Generation\ Learning
bash code/ultra/16d_formal_synthetic_export/run_step18_primary.sh
```

该入口固定 `step18_primary_step16c_final`、五组、seeds 20260718/20260719/20260720、200 epochs、
patience 30、batch 4、base channels 8、64 steps/epoch、`RESUME=1`。运行后不得根据中间 real test
指标改变预算、丢弃 seed 或调回生成模型；等待 15 组全部完成后再统一汇总。

### 42.52 2026-07-27 Step18 五组三 seed 正式主实验完成

`step18_primary_step16c_final` 已完成五组 x 三 seed 共 15/15 次训练。实验合同为
`passed=true`、`errors=[]`，synthetic train count 固定为 real_only=0，其余四组均为28；全部 run config
严格一致：200 epochs 上限、patience 30、batch 4、base channels 8、64 steps/epoch、seeds
20260718/20260719/20260720。所有 history 数值有限，每组每 seed 均生成 checkpoint 和16例 test metrics；
实际 63–115 epoch 停止均为正常 early stopping，不是训练中断。

三 seed 先在病例内平均，再对16例真实 test进行配对 sign-flip 检验。组均值如下：

```text
group         Dice     Recall   Precision  HD95     small-recall  large-Dice
real_only     0.3108   0.6951   0.3009     21.8134  0.7179        0.5703
traditional   0.3100   0.6656   0.3077     21.5197  0.6888        0.5766
copy_paste    0.2871   0.7934   0.2450     27.6594  0.8159        0.5867
step13        0.2655   0.7282   0.2485     24.6773  0.7639        0.5297
step16c       0.3083   0.5548   0.3555     20.6426  0.5678        0.5100
```

Step16C 相对 real-only 的正式结果：Dice 差 `-0.00249`，95% CI `[-0.04135, 0.03563]`，原始
`p=0.9046`、Holm `p=1.0`，没有增益证据。Recall 差 `-0.14027`，95% CI
`[-0.18526,-0.09831]`，Holm `p=0.00140`；小病灶 recall 差 `-0.15001`，95% CI
`[-0.22699,-0.07637]`，Holm `p=0.03909`，均为显著下降。Precision 差 `+0.05465` 和 HD95 差
`-1.17083` 方向较好，但 Holm 校正后均不显著。Large-lesion Dice 差 `-0.06029`，样本仅7例，
sign-flip/Holm 不显著。

病例层面 Step16C Dice 在16例中9例提高、7例下降，但077、306等少数较大负差抵消了收益。预测病灶体积
相对真值的中位比由 real-only 的5.388降到 Step16C 的2.446，结合 precision上升、recall下降，说明其主要
改变是减少过度分割、形成更保守的决策边界，而不是获得整体 Dice 增益。Generator-unseen仅4例：
Step16C/real-only Dice为0.4131/0.4119；generator-val 12例为0.2734/0.2771，均无足够证据支持泛化增益。

其他对照中，traditional 与 real-only 所有主指标均无显著差异；copy-paste 提高小病灶 recall但显著降低
precision；Step13 的 precision 和 HD95 显著变差。当前统计文件只直接检验各增强组相对 real-only，尚缺
预先声明的 Step16C 相对 traditional/copy-paste/Step13 直接配对检验，应作为下一步冻结统计补齐，不能
借此改模型或筛选有利指标。

主线结论必须如实写为：Step14D/16C/16D 已证明高分辨率条件生成链可行且生成质量通过门控，但在当前
训练规模（28个合成样本）和固定下游协议下，Step16C 合成增强未改善真实 test Dice，并牺牲 recall，
因此“生成学习改善分割”的主效用假设未获支持。禁止基于本次 test 回调主线模型、阈值或样本选择。
当前主线完成度约92%–95%，剩余为直接配对补充统计、结果哈希/冻结审计、论文图表与局限性整理。

### 42.53 2026-07-27 路线一最终闭合代码完成，等待服务器证据同步

已新增只读闭合入口 `run_finalize_step18_primary.sh` 和
`scripts/finalize_step18_primary.py`。它不训练、不推理、不打开 NIfTI；仅复核既有15次 Step18 run、
正式五组 manifest、Step16D gate及其绑定哈希，并生成：补充18项直接配对检验、病例差值、seed汇总、
论文主表、forest plot、全证据 SHA256、最终中文结论、`STEP18_FINAL_CLOSURE.json` 和状态文件。

补充多重比较家族严格限定为 Step16C 对 traditional/copy-paste/Step13 的3组×6指标，不把已属于主
确认性家族的 real-only 重复计入。代码已通过 `py_compile` 和9/9核心测试。

首次本地运行被审计正确阻止：本地 `step18_step16c_final` 仍是缺 Step13 的旧副本，且本地缺最终
`FORMAL_SYNTHETIC_GATE.json`、`generated_qc.csv` 仍为旧哈希 `39C95D9E...`。服务器正式训练使用的五组
manifest 已在此前截图确认，但不能以截图或推测替代最终文件哈希。需要同步：完整
`datasets/step18_step16c_final/`、最终 formal gate 和门控后 QC。同步前不得写
`PASS_MAINLINE_CLOSED`；同步后运行 finalizer，只有所有绑定哈希通过才完成路线一。

### 42.54 2026-07-27 路线一最终闭合 PASS

Step18 主线最终闭合已经完成，状态为 `PASS_MAINLINE_CLOSED`。同步后的五组 manifest、Step16D formal gate、门控后 QC 和正式 latent payload 均通过路径及 SHA256 绑定；只读 finalizer 共审计 15/15 次正式 run、240 行病例级结果、相同 16 例 test、训练合同、early stopping、有限 history、checkpoint、泄漏报告及 131 个证据文件，没有重新训练、重新推理或改变阈值。

冻结凭证：

```text
closure: code/ultra/18_downstream_validation/evaluation/step18_primary_step16c_final_closure/
status: PASS_MAINLINE_CLOSED
STEP18_FINAL_CLOSURE_SHA256=7F3C083A688CC451DF182363AAF136B62475F65D5CB8A1BFCF06A8236E934741
```

确认性主结果为 Step16C/real-only Dice 0.3083/0.3108，差值 -0.00249，95% CI [-0.04135, 0.03563]，Holm p=1.0；Recall 差 -0.14027（Holm p=0.00140），小病灶 Recall 差 -0.15001（Holm p=0.03909）。锁定结论是：Step14D/Step16C/Step16D 已证明高分辨率条件生成链可运行且正式合成质量通过，但当前 28 个 Step16C 合成样本未改善真实 test Dice，并存在显著 recall 代价。

补充直接比较也已完成：Step16C 相对 traditional、copy-paste、Step13 的 Dice 差分别为 -0.0017、+0.0213、+0.0429，补充家族 Holm p 分别为 1.0、1.0、0.7097，均无显著优势。对应 JSON、病例级差值 CSV、seed 汇总、论文表、forest plot、中文结论和证据清单位于上述 closure 目录。

路线一在既定协议内已 100% 闭合。不得再用这 16 例 test 回调主线生成模型、分割模型、阈值或合成样本选择。下一阶段若使用 dHCP/FeTA 或进行小病灶增强，必须作为独立外部数据分支预注册，并保留新的独立确认性测试队列。

### 42.55 2026-07-28 Step20 参数评估与新配对 MRI 导出代码完成并注册

新增独立目录 `code/ultra/20_generation_parameter_evaluation/`，用于路线一闭合后的推理参数敏感性研究和新随机 realization 导出。它不改动 Step14D/16C/16D 模型，不访问锁定的 16 例 test，也不使用 Step18 分割结果选择参数。扫描范围仅为 Stage1/Stage2 DDIM steps 与 CFG；13 个候选在固定 8 个 train-only 条件、两个 Stage1 checkpoint 和 lesion-conditioned/lesion-null 配对噪声下产生 416 个评估样本，输出候选级数值表和每候选三个平面的 39 张 montage。

正式协议已注册并绑定 7 个实现脚本：

```text
code/ultra/20_generation_parameter_evaluation/protocol/STEP20_PARAMETER_STUDY.json
SHA256=1A00D5D56B6041A49E7DDCFD94D15BCFB01748080CBBB9F72BD12397C3F1E657
screen_subjects=309,263,348,439,174,438,456,305
```

实现通过 `py_compile`、5/5 核心测试和六个 CLI 导入检查。正式运行顺序固定为：参数研究 -> 查看 `parameter_candidate_summary.csv` 与全部候选三视图 -> 人工参数 gate -> 使用全新且不重叠的 seed 导出 224 张 MRI -> 独立数值审计 -> 查看 21 页全量三视图 -> 最终数据集 gate。只有最终 `NEW_SYNTHETIC_SET_GATE.json=PASS` 且 `FINAL_DATASET_MANIFEST.csv` 的 224 行全部 `qc_pass=1` 才可使用。

正式新集固定包含 112 张有病灶 MRI 和 112 张 lesion-null MRI。有病灶样本的 paired annotation 是输入生成器的条件 mask，不是模型预测，也不代表生成了新的病灶形状；无病灶样本使用全零 mask。`lesion-null` 只能表述为反事实无病灶生成，不能在没有真实无病灶 ADC 队列验证时等同于临床健康分布。详细命令和科学边界见 Step20 `README_ZH.md`。

### 42.56 2026-07-29 Step20 参数研究完成，baseline 建议晋级

正式目录 `evaluation/step20_parameter_study_v1` 已完成。协议哈希与预注册值一致，运行回执中的三个核心
结果哈希均复核一致，`test_used=false`。结果包含 13 个候选、每候选 32 行、共 416 行样本指标；8 个固定
train-only 条件、两个 Stage1 模型变体和 lesion-conditioned/lesion-null 分支均完整，无样本级数值失败。
13/13 候选全部通过 20 项预注册数值检查，39/39 张候选三平面 montage 已逐张人工复核。

没有候选表现出稳定且清楚的视觉优势。将 Stage1 或 Stage2 DDIM 从 100 改为 50/200 只产生很小差异，
200 步未显示可证明的额外收益。Stage2 CFG 0.5 使图像偏柔散；`joint_guidance_low` 的 subject 174
`null v1` 在 axial、coronal、sagittal 三平面出现明显结构漂移，说明 numeric PASS 不能替代视觉门控。
Stage2 CFG 1.5 虽稍提高梯度和对比度，但同时降低多样性，未在全部病例和三平面形成一致优势。

按预注册选择规则，建议保留 `baseline`：Stage1 DDIM100/CFG1.5，Stage2 DDIM100/CFG1.0。该选择完全基于
train-only 参数筛查和三视图，不使用 Step18 test 或下游分割指标。当前还需在服务器由真实 reviewer
写入 `PARAMETER_SELECTION_GATE.json=PASS`，之后依次执行全新 224 张配对 MRI 导出、独立数值审计、
21 页全量三视图检查和最终 `NEW_SYNTHETIC_SET_GATE`；在最终 gate 前，新数据仍不可进入后续实验。

### 42.57 2026-07-29 Step20 全新配对 MRI 正式导出完成

`outputs/step20_new_synthetic_v1` 已从服务器同步并通过导出层完整性检查。运行回执状态为
`NEW_SYNTHETIC_EXPORT_COMPLETE_REQUIRES_QC`，参数为已晋级的 baseline：Stage1 DDIM100/CFG1.5、
Stage2 DDIM100/CFG1.0。56 个 train-only 来源各有两个 variant，并分别生成 lesion-conditioned 和
lesion-null 分支，合计 112+112=224 张 MRI；新采样 seed 为 Stage1 20263001/20263002、Stage2
20264001/20264002，未读取 test。

两个 CSV 均有 224 行，sample ID 和图像路径全部唯一；224/224 个图像及其标注路径存在，逐行 SHA256
全部匹配。112 个有病灶样本均有非零条件 mask，112 个 lesion-null 样本均记录零病灶体素并引用同一
哈希绑定的全零 mask。当前全部 `qc_pass=0` 和 `PENDING_INDEPENDENT_QC` 是审计前占位状态，不是生成
失败。正式独立数值审计和 21 页三视图人工审查尚未完成，故当前数据仍未获使用授权。

本地尚缺服务器生成的 `evaluation/step20_parameter_study_v1/PARAMETER_SELECTION_GATE.json`，其预期
SHA256 为 `601E91830562990C61EEBABB8687FE591DEF44BE2C2104D0BC9FBF87E3EDDFFD`；应补同步以闭合本地证据链。
服务器下一步运行 `DEVICE=cuda DISTANCE_BATCH_SIZE=4 bash
code/ultra/20_generation_parameter_evaluation/run_audit_new_set.sh`。仅当输出
`NUMERIC_PASS_REQUIRES_VISUAL_REVIEW` 时，才继续同步 audit 目录并检查全部 21 张 montage。

### 42.58 2026-07-29 Step20 独立 audit 与全量视觉门控通过

参数 gate 已补同步并通过 SHA256 复核：状态 `PASS`，选择 baseline，哈希
`601E91830562990C61EEBABB8687FE591DEF44BE2C2104D0BC9FBF87E3EDDFFD`。正式数据集 audit summary 状态
为 `NUMERIC_PASS_REQUIRES_VISUAL_REVIEW`、`flags=[]`，哈希
`4C2AE3A9FFBEB3F0337D62C08CB1EEBF7D3E48B28B99F2A0D96A027561C55F38`。23/23 项数值检查全部通过，
224/224 样本 numeric PASS，56 个 train-only 来源齐全且未使用 test。

核心结果：Q 最大误差 `6.85e-7`、low preservation 最大误差 `1.43e-6`；四项 low/residual manifold
fraction 均为 1.0；lesion variant diversity 中位数 0.7891；条件响应比中位数 14.6871，110/112 对大于
1；lesion/null 梯度中位数 0.02710/0.02702，support Dice 0.66422/0.67032。

21/21 张 axial/coronal/sagittal montage 已逐页复核。没有空脑、断裂、系统性条纹或棋盘格、分支级
塌缩和阻断性解剖伪影；有病灶和 lesion-null 配对总体合理。现存各向异性、块状边缘及少量偏亮/偏模糊
属于已知模型局限，没有形成新增系统性失败。subject 305 的两个 variant 响应比分别为 0.9461/0.8404，
是需保留的局部非特异响应风险，但图像未崩坏且不违反 98.2% 全局响应门槛。

因此建议最终 `NEW_SYNTHETIC_SET_GATE=PASS`。服务器仍需实际运行最终 gate 脚本，只有生成的
`FINAL_DATASET_MANIFEST.csv` 恰为 224 行且全部 `qc_pass=1` 后，112 张有病灶和 112 张反事实无病灶
MRI 才获得正式下游使用授权。本结论不改写 Step18 已冻结的“当前 28 个合成增强未提高 Dice 且降低
recall”结果。

### 42.59 2026-07-29 Step20 最终新数据集 gate PASS，正式闭合

最终 `NEW_SYNTHETIC_SET_GATE.json` 已生成并复核为 `PASS`，`numeric_pass=true`、全部五项人工审查
通过、`downstream_use_authorized=true`、`test_used=false`。gate SHA256 为
`967FF4CE606D82B031848F6965EBEBE162C37600C5E95ED66C96E15B23DC489D`，与
`FINAL_DATASET_STATUS.txt` 登记值一致；audit summary、`FINAL_DATASET_MANIFEST.csv` 和
`FINAL_DATASET_QC.csv` 的 gate 登记哈希也全部匹配实际文件。

两个最终 CSV 均为 224 行和 224 个唯一 sample ID，224/224 行的 numeric、manual、QC 标志均为 1，
状态全部为 `QC_PASS`。数据由 112 张 lesion-conditioned 和 112 张 lesion-null MRI 构成，覆盖 56 个
train-only 来源，每个来源严格四行；所有图像和标注路径均存在，test 隔离完整。

Step20 至此按预注册协议正式完成。后续使用必须读取
`evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv`，而不是导出阶段的 pending manifest。
有病灶标注是条件 mask 而非模型预测，lesion-null 是反事实无病灶生成；subject 305 的局部非特异响应
仍作为局限性报告。该数据集获准用于新的独立实验，但不能追溯性改写 Step18 已冻结的无 Dice 增益和
recall 下降结论。


### 42.60 2026-08-02 Step19D oracle 高频恢复审计完成，未晋级

Step19C 的 stochastic High64 已冻结后，Step19D 确定性 paired 高频 refiner 完成首个正式 FP32 seed：
`step19d_oracle_bc24_fp32_seed20260738`。它在 true-low32 oracle 条件下能稳定恢复脑室、皮层和病灶边缘，
30 张 validation 三视图人工检查未见随机噪声或结构断裂；但这是 oracle 上限验证，不能等同于完整生成链质量。

独立数值审计仍按预注册“任何一项不得低于 Step16C”规则失败：Step19D gradient median `0.0268071`，
低于冻结 Step16C 地板 `0.0271087`（约 1.1%）；support MAE/Dice 虽改善为 `0.219659/0.656804`，
但不能抵消清晰度门禁失败。已写入 `19d.../ORACLE_VISUAL_GATE.json`，状态为 `FAIL`，
`numeric_status=NUMERIC_FAIL_RETAIN_STEP16C_BASELINE`，`test_used=false`。

当前课题生产质量地板仍为 Step16C Stage2（base_channels=40，seed20260727）。不得训练第二个 Step19D seed、
继续增加 Step19C High64 epoch、使用 generated-low32 OOF 或访问 test。若继续优化，只能新建独立的 Step19D-v2/19E，
预先加入 decoded gradient/edge 约束并保留本次失败证据；不得修改本次阈值或把 oracle 视觉可接受写成晋级 PASS。


### 42.61 2026-08-02 Step19E 进入独立 redesign 阶段

Step19D 已正式 FAIL，Step16C Stage2 仍是唯一生产质量地板。为解决 Step19D 轻度过平滑，已新建独立
`code/ultra/19e_decoded_edge_guided_refiner/`，不覆盖 Step19D，不访问 test，不增加 Step19C High64 epoch，
也不把 Step19D 的失败改记为 PASS。

公开方法检索得到的可迁移结论是：对当前 paired 3D MRI，最有希望的是确定性 coarse-to-fine/residual
重建，并将冻结解码后的 image gradient、high-frequency 和结构保真纳入训练；直接再上 stochastic diffusion
会重新引入已观测的噪声风险。参考论文包括 LRD-ESR-Net（IEEE TMI 2026）、HD-MCVN（Phys Med Biol 2026）、
Res-SRDiff（Phys Med Biol 2025）、IM-Diff（IEEE JBHI 2025）和 fetal MRI orientation-aware diffusion（PMLR 2026）。

Step19E 默认从 Step19D checkpoint warm-start，加入 decoded MRI MAE/gradient/high-frequency/energy loss，
并保留 latent 约束。当前本地 smoke 已通过：

```text
py_compile PASS；Bash syntax PASS；pytest 2/2 PASS
GPU FP32 1-batch backward PASS；OOM/NaN=false；test_used=false
```

下一步仅运行服务器 smoke；只有 smoke 审计通过后，才考虑正式 seed 20260740。


### 42.62 2026-08-02 Step19E 服务器 smoke PASS，首个正式 seed 获准

`step19e_edge_smoke_seed20260740` 已通过工程审计：2 epoch，4/2 train/validation 病例，
best checkpoint SHA256 `2946AF68457A5CF2B0AA8CDE89845565DF921C0DAB63BD6A76BCC6C449C6E26B`。
142/142 个 EMA 张量真实更新且全部有限，decoded gradient energy 朝目标方向改善，
没有 AMP 跳步、假训练或 test 访问。该 smoke 不是质量证据；当前只授权唯一正式 seed `20260740`，
正式结果同步后必须先审计，再决定 validation sampling。


### 42.63 2026-08-02 Step19E 首个正式 seed 训练审计 PASS

`step19e_edge_bc24_fp32_seed20260740` 完成 100 epoch，best epoch 100，正式 checkpoint SHA256
`18401BDF3BF3619E45FE35F0623E9C5638D21CD596FAB8DA049DEAB82B22A1B0`。全部历史数值有限，
142/142 个 EMA 张量真实更新。validation decoded gradient energy 从 `0.0268205` 提高至 `0.0283933`，
明显接近目标 `0.0305633`；latent MAE 和 cosine 同时改善。当前不追加 epoch，不访问 test，
只授权冻结 10 例 validation 的确定性 sampling。
### 42.64 2026-08-02 Step19E oracle validation 数值与视觉门禁 PASS

冻结 sampling `step19e_edge_bc24_fp32_seed20260740_val` 已完成10/10个 validation 病例，payload SHA256 为
`74839026D91480711FBA02072041212F306764E5F90D385FD4EE9CF9EFC2FAA8`，Q2 最大误差
`2.5332e-7`，`test_used=false`。独立 audit 状态为
`NUMERIC_PASS_REQUIRES_STEP16C_NONDEGRADATION_VISUAL_REVIEW`，`flags=[]`，全部11项检查通过。

关键中位数如下：Step19E latent MAE `0.0889673`，优于 Step19D 的 `0.0914356`；decoded paired MRI MAE
`0.0210938`，优于 Step19D 的 `0.0212353`；gradient energy `0.0281411`，比 Step19D 的 `0.0268071`
更接近 real-AE `0.0302733`，并高于冻结 Step16C 地板 `0.0271087`；support MAE/Dice 为
`0.219042/0.656212`，均未低于 Step16C。最大逐病例 latent MAE 比值为 `1.03713`，未触发10%退化阈值。

10个病例的 axial/coronal/sagittal 共30张原始面板已全部人工复核。Step19E 在所有病例中保留 true-low32
解剖结构，没有随机噪声、结构断裂、边界振铃或 support 泄漏；相对 Step19D 是一致但幅度较小的清晰度改善。
正式 `EDGE_VISUAL_GATE.json` 已记录为 `PASS`，SHA256 为
`95EBCFB00759425327F301F9929081E541A05EA24C41E76B72EAC1A52F69982B`。

该 PASS 严格限定为 oracle High64 模块，不授权完整生成链质量声明、第二 seed、追加 epoch 或 test。
下一步只授权把冻结 Step19E 应用于 generated-low32 validation，和 low32-only、Step19E-oracle、Step16C
做端到端无训练诊断；若全链仍差，则瓶颈明确位于低频/Mid32 解剖生成，不能继续在 High64 上绕行。
### 42.65 2026-08-02 Step19E generated-low32 全链门禁 FAIL，Step19F 获准

冻结的20个 generated-low32 validation 输入已用 Step19E 确定性处理，payload SHA256 为
C1864B9E8946747158104E04E128E51D38A32A98ACB2BEC96E49B2A45BC9505B。20/20 样本的 decoded
gradient distance 均比 low32-only 更接近 real-AE；中位 gradient energy 从 0.0222214 提高到
0.0290008，接近 real-AE 0.0302733，也优于 Step16C 0.0271087。Q2 最大误差
2.6822e-7，low32 preservation 最大误差 4.7684e-7，多样性比中位数 1.20525，均通过。

唯一 numeric flag 为 support_dice_not_materially_worse_than_low32_only：marginal support Dice
0.670662 -> 0.659540，下降 0.011122，略超冻结容差 0.01。虽然14/20个配对样本的 Dice 实际上升、
配对变化中位数为 +0.010759，但不能事后改用另一种聚合规则覆盖预注册失败。

30张 axial/coronal/sagittal 面板已全部做诊断性复核。Step19E 在所有病例中去除了 low32 块状感并恢复
连续脑组织，没有随机噪声；整体清晰度通常达到或超过 Step16C。但病例178和290存在真实的边界/support
收缩，因此不是纯统计假象。正式 GENERATED_FULL_CHAIN_GATE.json 状态为 FAIL，SHA256
775A943FE14FAE7487FD401A33D040F758D7BFE5195201ECC1AA524D1957A2B2。Step16C 继续作为生产地板。

已实现独立 Step19F code/ultra/19f_train_only_oof_gain_calibration/。它不训练新模型，只在56例
train-only Mid32 cross-fit OOF 上比较冻结增益 0.70/0.80/0.90/1.00；候选必须满足 support、
gradient improvement 与不过度锐化门槛，再选择 decoded gradient 最接近 real-AE 的系数。
只有 train-only calibration PASS 才允许把唯一系数一次性应用到冻结 validation；禁止 validation 反向调参、
第二 seed、追加 epoch与 test。

### 42.66 2026-08-02 Step19F train-only 修补及发布前终检完成

Step19F 已移除会读取 Step16C validation `.pt` 的旧通用输入验证路径，改为
`verify_train_only_inputs`：只索引56例 Mid32 cross-fit OOF train 病例；冻结 validation gate 仅用于核对登记哈希，
不载入 validation 样本；test 继续物理隔离。候选增益仍严格冻结为 0.70/0.80/0.90/1.00，未改变任何失败阈值。

修改后已通过 Python 语法检查、shell 语法检查和本机 `nnunet` 环境 CLI 导入检查；CLI 中不存在旧的
`--baseline-samples` 参数。当前本地尚无 `calibration/step19f_oof_gain_calibration_v1/`，状态是
`READY_TO_RUN_TRAIN_ONLY_CALIBRATION`，不是 PASS。下一步只运行一次 Step19F OOF 校准；输出同步后必须先审计
候选逐项指标、唯一入选系数、输入哈希和 `test_used=false`，不得直接进入 frozen validation。

### 42.67 2026-08-02 Step19F train-only 校准 PASS，但完整生成链等价闭合为 FAIL

正式 `step19f_oof_gain_calibration_v1` 已完成。四个冻结增益 0.70/0.80/0.90/1.00 均满足 train-only
OOF 门槛，按预注册的“合格候选中 decoded gradient 最接近 real-AE”规则唯一选中 `gain=1.0`。
56/56病例梯度距离改善；gain=1.0 的 gradient energy 中位数为0.028984，real-AE为0.029666，
support MAE/Dice 配对变化中位数为 -0.015251/+0.008742。12个代表病例三视图未见新增随机噪声、振铃或
结构断裂。official validation 未参与选择，test_used=false。

逐病例风险仍保留：gain=1.0 下19/56病例 support Dice 下降，8例下降超过0.005；病例350最差，
Dice变化 -0.026201、MAE变化 +0.041785。不能事后把冻结的中位数规则替换为最差病例规则，但该异质性说明
High64不能稳定修复 Mid32 的错误解剖边界。

由于 selected gain 恰好为1.0，而既有 Step19E frozen validation 使用的公式正是
`generated_parent + predicted_high_residual64`，新的 frozen validation 与旧输出逐像素完全相同。
为避免无信息增益的重复 validation 查看，已生成只读哈希闭合：
`code/ultra/19f_train_only_oof_gain_calibration/evaluation/step19f_selected_gain_frozen_validation_v1/FROZEN_VALIDATION_CLOSURE.json`，
状态 `FROZEN_VALIDATION_FAIL_SELECTED_GAIN_EQUIVALENT_TO_STEP19E`，SHA256
`DDFCF01C9827DCE226CE1A2EFD41C897752A6B3F0047022E44F93F48A3063DA7`。

因此 Step19F 的准确结论是“train-only 校准本身 PASS，但没有改变完整生成链，冻结 validation 继续继承
Step19E FAIL”：support Dice 0.670662 -> 0.659540，下降0.011122，超过0.01容差。Step16C继续作为生产
质量地板。禁止重复运行 frozen validation、第二 seed、追加 High64 epoch、访问 test 或放宽阈值；
下一阶段直接重构 Mid32/低频解剖生成。

### 42.68 2026-08-02 Step19G 确定性 Mid32 重构实现完成，等待服务器 smoke

Step19F 选中的 gain=1.0 与既有 Step19E frozen validation完全等价，完整链无法通过增益调节改善。因此新建
`code/ultra/19g_deterministic_mid32_refiner/`，把唯一瓶颈转向 Mid32/低频解剖生成，不修改此前任何证据。

根因审计显示，旧 Mid32 从随机Q2噪声执行100步DDIM，训练只用加权v-MSE；同时把随机Stage1 OOF-low16与同病例
真实mid residual当成配对目标。该输入并不与真实MRI逐像素配对，容易迫使中频残差补偿不可修复的低频差异，
造成“统计指标通过但空间解剖漂移”。

Step19G 保留Stage1作为全局多样性来源，将Mid32改为确定性16→32 refiner。模型严格复用Step19E
oracle-PASS边缘先验的状态布局；真实low16分支使用paired Q2 latent和冻结自编码器的全MRI
MAE/gradient/high-frequency/energy监督，OOF-low16分支仅做同条件预测一致性，不再计算伪paired-real误差。
输出强制Q2投影，输入low16可精确保持。

当前仅实现train-only fold0 smoke。输入哈希链验证为45 fit/11 heldout、56/56 OOF覆盖、零病例泄漏；
官方validation样本未加载且不用于Step19G epoch选择，test未访问。但warm-start权重和重构触发器来自上游
validation证据，未来质量声明必须使用新的外部或前瞻锁定holdout。

本地已通过Python/CLI/Bash检查、4/4核心测试、真实Step19E权重严格加载，以及RTX 4070 8GB上一例真实冻结
自编码器decoded-loss两epoch前向/反向；无OOM/NaN，heldout score 0.696003→0.695798。CUDA avg_pool3d和
trilinear-upsample反向不是跨GPU逐位确定，已在合同中披露。当前状态仅为
`READY_FOR_SERVER_FOLD0_SMOKE`，不得直接运行正式五折或官方validation。