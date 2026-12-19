# Step19B：外部解剖预训练驱动的新生儿 MRI 生成

## 当前结论

Step19 Phase A 已证明外部 T2 解剖预训练可提升 BONBID 新生儿 ADC 的 128^3 重建。Step19B 不把自编码器作为额外 teacher loss，而是将通过提升的 BONBID 自编码器转换为冻结的 `HighResAutoencoder`，重新编码潜变量，并从随机初始化重新训练 Stage1 与 Stage2。

固定结构：

```text
ADC 1x128^3 -> frozen Step19B AE -> mu 2x64^3
mu -> exact low 2x16^3 + Q-residual 2x64^3
Stage1: conditional low16 diffusion
Stage2: conditional projected Q-residual diffusion
```

旧 Step14D/Step16C diffusion checkpoint 与新潜变量分布不兼容，禁止加载或续训。Phase B 只允许 56 train + 10 validation；16 test 只保存锁定 ID，不得包含 test tensor、NIfTI 路径、哈希或逐病例统计。

## 固定选择

- Phase A promotion：`PROMOTED`，`test_used=false`。
- 自编码器选择规则：两个 promoted seed 中 transfer validation lesion-L1 最低者。
- 固定结果：seed `20260729`，lesion-L1 `0.017817063909024`。
- 源 checkpoint SHA256：`9A61862DB0BD1ACAEDFC3DBC2E7F4CC3C31D64E088A9683DDB1E3E562B8005B7`。
- 转换必须满足 `mu/logvar/reconstruction max_abs <= 1e-7`。
- Stage1 正式种子：`20260730, 20260731`。
- Stage1 固定采样种子：`20260801..20260804`。
- 五折 cross-fit 种子：`20260740..20260744`。
- Stage2 正式种子：`20260732, 20260733`。
- Stage2 固定配置：base40、physical/effective batch 1/4、400 epochs、DDIM100、CFG1.0。

## 严格运行顺序

所有命令从仓库根目录执行：

```bash
cd ~/Projects/Generation\ Learning
conda activate infants
```

### A. 转换与等价审计

```bash
bash code/ultra/19b_external_anatomy_generation/run_prepare_integration.sh
```

必须看到三项最大误差均不超过 `1e-7`。随后：

```bash
DEVICE=cuda bash code/ultra/19b_external_anatomy_generation/run_export_train_val_latents.sh
```

输出形状必须是 `[66,2,64,64,64]`，splits 只能是 train/val。

### B. 多尺度数据与双视觉门

```bash
bash code/ultra/19b_external_anatomy_generation/run_build_dataset.sh
bash code/ultra/19b_external_anatomy_generation/run_audit_dataset.sh
```

独立审计必须是 `NUMERIC_PASS_REQUIRES_VISUAL_REVIEW`。同步 `audit/dataset_contract/` 后由 Codex 检查，再记录 support gate；不得预先填写 PASS。

```bash
DECISION=PASS REVIEWER='jackey+Codex' NOTE='<基于实际 montage 的结论>' \
bash code/ultra/19b_external_anatomy_generation/run_record_support_gate.sh

DEVICE=cuda bash code/ultra/19b_external_anatomy_generation/run_scale_audit.sh
```

同步三方向 scale montage 后复核，再记录：

```bash
DECISION=PASS SELECTED_LOW_SIZE=16 REVIEWER='jackey+Codex' NOTE='<三方向实际结论>' \
bash code/ultra/19b_external_anatomy_generation/run_record_scale_gate.sh
```

### C. Stage1 正式双种子

先 smoke：

```bash
DEVICE=cuda bash code/ultra/19b_external_anatomy_generation/run_stage1_smoke.sh
```

每个正式 seed 均按 train -> sample -> audit -> 人工 gate，完成一个并复核后才开始下一个：

```bash
SEED=20260730 DEVICE=cuda RESUME=0 \
bash code/ultra/19b_external_anatomy_generation/run_stage1_train.sh

SEED=20260730 DEVICE=cuda \
bash code/ultra/19b_external_anatomy_generation/run_stage1_sample_val.sh

SEED=20260730 DEVICE=cuda \
bash code/ultra/19b_external_anatomy_generation/run_stage1_audit_val.sh
```

人工复核后才能运行 `run_stage1_record_gate.sh`。seed `20260731` 完全重复同一流程。两门均 PASS 后：

```bash
bash code/ultra/19b_external_anatomy_generation/run_stage1_promote_two_seeds.sh
```

### D. 五折 train-only cross-fitting

五折必须逐折运行，不并行正式训练：

```bash
FOLD=0 DEVICE=cuda RESUME=0 bash code/ultra/19b_external_anatomy_generation/run_stage1_crossfit_fold.sh
# 完成并检查后依次改为 FOLD=1,2,3,4
```

五折完成后：

```bash
DEVICE=cuda bash code/ultra/19b_external_anatomy_generation/run_stage1_export_oof.sh
DEVICE=cuda bash code/ultra/19b_external_anatomy_generation/run_stage1_audit_oof.sh
```

同步 OOF 三方向图，人工复核后才能记录 `run_stage1_record_oof_gate.sh`。

### E. Stage2 正式双种子

OOF gate PASS 后先 smoke：

```bash
DEVICE=cuda bash code/ultra/19b_external_anatomy_generation/run_stage2_smoke.sh
```

每个 seed 均按 train -> sample -> audit -> 人工 gate：

```bash
SEED=20260732 DEVICE=cuda RESUME=0 \
bash code/ultra/19b_external_anatomy_generation/run_stage2_train.sh

SEED=20260732 DEVICE=cuda SAMPLE_BATCH_SIZE=1 \
bash code/ultra/19b_external_anatomy_generation/run_stage2_sample_val.sh

SEED=20260732 DEVICE=cuda \
bash code/ultra/19b_external_anatomy_generation/run_stage2_audit_val.sh
```

人工复核后才能运行 `run_stage2_record_gate.sh`。seed `20260733` 完全重复。两门均 PASS 后：

```bash
bash code/ultra/19b_external_anatomy_generation/run_stage2_promote_two_seeds.sh
```

## 测试集边界

当前代码只开放到 Stage2 validation promotion。promotion 前不提供 final-test 入口。promotion 完成后，需要根据最终 checkpoint 与全部 evidence SHA256 单独生成并审计一次性 test protocol；该协议冻结后才允许首次编码/读取 16 个 test 病例，而且 test 结果不得返回调参。

## 本地运行验证

2026-07-29 已完成：

- 全部 Python 文件 compileall。
- Step19 -> HighResAutoencoder 严格转换：三项 max-abs 均为 `0.0`。
- CUDA 导出 66 例 train/val 潜变量。
- 构建独立 66 例 multiscale payload。
- dataset independent audit：`NUMERIC_PASS_REQUIRES_VISUAL_REVIEW`。
- train-only support 与三方向 low16/low32 montage 复核。
- Stage1 两轮、两批次 CUDA forward/backward/checkpoint smoke。

本地 smoke 不证明生成质量，服务器正式结果仍必须逐阶段复核。
