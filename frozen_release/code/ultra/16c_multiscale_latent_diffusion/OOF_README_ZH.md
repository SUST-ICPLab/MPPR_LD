# Step16C Stage 1 五折 OOF 运行手册

## 1. 当前授权边界

只有 `STAGE1_TWO_SEED_PROMOTION.json` 为 PASS 后才能运行本流程。本阶段仅生成56例 train 的 out-of-fold low：

- 不使用10例正式 validation 训练或选择 checkpoint；
- 不访问16例锁定 test；
- 不训练 Stage 2；
- 不把任何 OOF 样本送入 Step18。

每折 held-out 病例从不参与该折模型的训练、normalization 或 checkpoint selection。训练预算固定为3290 optimizer updates，来源是两个预先完成的 PASS 模型最佳训练预算的中位数：`median(450x7, 490x7)=3290`。每折不做 early stopping，避免 held-out/validation 泄漏。

## 2. 训练五折

服务器进入环境：

```bash
cd ~/Projects/Generation\ Learning
conda activate infants
```

建议逐折运行。fold 0：

```bash
FOLD=0 \
RESUME=0 \
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_crossfit_fold.sh
```

依次将 `FOLD` 改为 `1`、`2`、`3`、`4`。中断后使用同一 fold：

```bash
FOLD=0 \
RESUME=1 \
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_crossfit_fold.sh
```

正式配置不可更改：

```text
fold seeds       = 20260740,20260741,20260742,20260743,20260744
fold counts      = 11,11,11,11,12 held-out
fit counts       = 45,45,45,45,44
batch size       = 8
optimizer updates= 3290
base channels    = 48
EMA              = 0.999
validation used  = false
test used        = false
```

每折完成后检查：

```bash
cat code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_crossfit_fold0/training_summary.json
```

必须看到 `completed_optimizer_updates=3290`，并且三个 leakage 字段均为 false。

## 3. 导出56例 OOF low

五折全部完成后运行：

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 \
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_export_oof.sh
```

输出：

```text
code/ultra/16c_multiscale_latent_diffusion/oof/step16c_stage1_crossfit_v1/stage1_train_oof_low.pt
code/ultra/16c_multiscale_latent_diffusion/oof/step16c_stage1_crossfit_v1/oof_export_summary.json
```

采样固定为 DDIM100、CFG1.5、FP32。每个训练病例恰好由没有见过自己的 fold 模型生成一次 matched OOF low，并用同一初始噪声生成 lesion-null 反事实。随机生成结果不是对应真实病例的配对预测，不得计算或报告配对 PSNR/SSIM/MAE。

## 4. 独立 OOF 审计

```bash
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage1_audit_oof.sh
```

必须检查：

```bash
cat code/ultra/16c_multiscale_latent_diffusion/evaluation/step16c_stage1_crossfit_oof_gate/OOF_AUDIT_STATUS.txt
```

预期状态：

```text
NUMERIC_PASS_REQUIRES_OOF_VISUAL_REVIEW
```

将下列文件同步到本地交给 Codex：

```text
stage1_oof_audit_summary.json
oof_fold_metrics.csv
oof_decoded_support_metrics.csv
stage1_oof_sagittal.png
stage1_oof_coronal.png
stage1_oof_axial.png
```

审计会逐折重算 fit-only normalization、验证 held-out 零泄漏、检查生成流形/近复制/条件响应，并用冻结 decoder 对全部56例检查 anatomical support。三张 montage 每折选首尾各1例，共10例覆盖全部五折。

## 5. 人工 OOF gate

只有 numeric `flags=[]` 且人工确认五折三视图均无空脑、断裂、大块伪影或结构塌缩后，才能运行 `run_stage1_record_oof_gate.sh`。在获得真实结果前不得预填 PASS NOTE。

正式 `OOF_VISUAL_GATE.json` 为 PASS 后，只代表 OOF low 可以作为 Stage 2 训练条件，并授权实现和验证 Stage 2；它仍不授权 test 或 Step18。
