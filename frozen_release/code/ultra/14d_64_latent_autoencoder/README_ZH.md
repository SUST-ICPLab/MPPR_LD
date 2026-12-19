# Step14D：64³ Spatial Latent Autoencoder

本阶段保持输入、病例划分、loss、optimizer、seed 体系和 mu reconstruction 不变，只把 spatial latent 从 32³ 提高到 64³。

## 实验候选

| 模型 | Contract | Latent scalars | 用途 |
|---|---|---:|---|
| Step14C c1-s32 | 1×32³ | 32,768 | 空间分辨率机制基线 |
| Step14C c4-s32 | 4×32³ | 131,072 | 当前工程基线 |
| Step14D c1-s64 | 1×64³ | 262,144 | 第一候选 |
| Step14D c2-s64 | 2×64³ | 524,288 | c1容量不足时的第二候选 |

Step14D 首选使用 physical batch 4、gradient accumulation 1，与已完成 Step14C 实验严格一致。只有发生 CUDA OOM 时才依次降级为 batch2/accumulation2 或 batch1/accumulation4；降级必须记录，因为按 microbatch 计算的归一化 loss 与 physical batch4 并非数学上完全等价。

## 科学顺序

~~~
实际 NIfTI preprocessing audit
→ c1-s64 smoke
→ c1-s64 正式训练
→ validation paired comparison
→ validation PASS 后冻结模型
→ final test 一次
→ test PASS 后导出 latent
→ 重新训练兼容的新 diffusion
~~~

不要同时修改 decoder、loss 或输入尺寸。这些属于后续独立 ablation。

## 第1步：实际 NIfTI 预处理审计

~~~bash
conda activate infants
cd ~/Projects/Generation\ Learning

bash code/ultra/14d_64_latent_autoencoder/run_preprocessing_audit.sh
~~~

输出：

~~~
code/ultra/14d_64_latent_autoencoder/audit/preprocessing_contract/
  preprocessing_case_audit.csv
  preprocessing_audit_summary.json
  preprocessing_audit_report.md
~~~

查看：

~~~bash
cat code/ultra/14d_64_latent_autoencoder/audit/preprocessing_contract/preprocessing_audit_report.md
~~~

只有报告中的下列值为 True 才继续：

~~~
Isotropic 64 latent allowed by structural checks: True
~~~

如果脚本返回 exit code 2，说明 fixed split 数量、实际 shape、处理后 spacing、axis code、有限强度或 image/mask affine 至少存在不一致。停止训练并检查 CSV flags。默认预期处理后 spacing 为 1×1×1；如果项目的正式预处理 contract 明确采用其他统一 spacing，应先核实后通过 `--expected-spacing` 显式指定，不能仅为了让 gate 通过而修改。

## 第2步：c1-s64 smoke training

~~~bash
ARM=highres_c1_s64 \
RUN_NAME=step14d_smoke_c1_s64 \
EPOCHS=1 PATIENCE=1 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 DEVICE=cuda \
OVERWRITE=1 \
bash code/ultra/14d_64_latent_autoencoder/run_train_step14d.sh
~~~

必须确认：

- forward/backward 正常；
- CUDA 没有 OOM；
- physical/effective batch size 均为4；
- latent_shape=1×64×64×64；
- best.pt 正常生成。

若 OOM，AMP 默认已经开启。先尝试 batch2/accumulation2，再尝试 batch1/accumulation4。不要立即改变 base channels；如果最终必须改变 base channels，则现有基线也要用相同设置重训。

## 第3步：正式 validation ablation

~~~bash
ARM=highres_c1_s64 \
EPOCHS=100 PATIENCE=20 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 \
DEVICE=cuda RESUME=1 \
bash code/ultra/14d_64_latent_autoencoder/run_14d_validation_ablation.sh
~~~

这个命令自动完成：

1. 读取 preprocessing audit gate；
2. 训练 c1-s64；
3. 在固定10个 validation subjects上评估 c1-s32；
4. 在相同 validation subjects上评估 c4-s32；
5. 评估 c1-s64；
6. 生成 c1-s64 vs c1-s32 paired report；
7. 生成 c1-s64 vs c4-s32 paired report。

重点结果：

~~~bash
cat code/ultra/14d_64_latent_autoencoder/evaluation/validation_highres_c1_s64_vs_c1_s32/GATE_PASS.txt
cat code/ultra/14d_64_latent_autoencoder/evaluation/validation_highres_c1_s64_vs_c4_s32/GATE_PASS.txt
~~~

两个 gate 都为 PASS，才能进入第5步。

如果最终 exit code 为2，通常是至少一个 validation gate 为 FAIL，并不一定代表训练崩溃。检查：

~~~bash
cat code/ultra/14d_64_latent_autoencoder/evaluation/validation_highres_c1_s64_vs_c4_s32/ablation_report.md
~~~

## 第4步：仅当 c1-s64 validation 不足时测试 c2-s64

如果 c1-s64 相比 c1-s32 改善，但相对 c4-s32 因病灶或边界容量不足而 FAIL，再运行：

~~~bash
ARM=highres_c2_s64 \
EPOCHS=100 PATIENCE=20 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 \
DEVICE=cuda RESUME=1 \
bash code/ultra/14d_64_latent_autoencoder/run_14d_validation_ablation.sh
~~~

不要在看到 c1 validation 结果前预先训练 c2，避免无必要计算和反复试验。

## 第5步：冻结候选后运行 final test

若 c1-s64 的两个 validation gate 都 PASS：

~~~bash
ARM=highres_c1_s64 DEVICE=cuda \
bash code/ultra/14d_64_latent_autoencoder/run_14d_final_test.sh
~~~

若最终选择 c2-s64：

~~~bash
ARM=highres_c2_s64 DEVICE=cuda \
bash code/ultra/14d_64_latent_autoencoder/run_14d_final_test.sh
~~~

重点结果：

~~~
evaluation/test_<arm>_vs_c4_s32/
  ablation_summary.json
  ablation_report.md
  paired_case_differences.csv
  GATE_PASS.txt
~~~

final test 只能在候选冻结后运行，不用 test 指标返回调 loss、通道数或 decoder。

## 第6步：test PASS 后导出 latent

以 c1-s64 为例：

~~~bash
ARM=highres_c1_s64 \
DEVICE=cuda BATCH_SIZE=1 \
bash code/ultra/14d_64_latent_autoencoder/run_export_step14d_latents.sh
~~~

输出包含 raw mu latents、subject split metadata，以及只基于 train subjects 计算的 channel normalization。

64³ latent 与旧 32³、16³ diffusion checkpoint 都不兼容，必须从头训练新 diffusion。

## 后续独立 ablation

只有 Step14D spatial ablation 完成后，才依次考虑：

1. trilinear vs nearest/sub-pixel decoder upsampling；
2. 3D MS-SSIM loss；
3. Laplacian pyramid loss；
4. train-only global ADC normalization；
5. coarse-to-fine latent diffusion。

每次只改变一个主变量。
