# Step16B：2×64³ 固定划分条件 Latent Diffusion

本目录用于冻结的 Step14D `highres_c2_s64` Autoencoder。新 diffusion 必须从头训练，不能
加载任何旧 `8×16³` 或 `4×32³` diffusion checkpoint。

## 1. 固定合同

~~~text
Autoencoder input    = 1×128×128×128
Latent               = 2×64×64×64
Condition            = 2×64×64×64（lesion + foreground）
Train / val / test   = 56 / 10 / 16
Checkpoint selection = fixed 10-case validation only
Test use             = training期间完全隔离
Latent normalization = train-only statistics from Step14D export
~~~

## 2. 上传到服务器

上传整个目录：

~~~text
code/ultra/16b_64_latent_diffusion/
~~~

并确认以下冻结文件已经在服务器：

~~~text
code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64/best.pt
code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt
~~~

登录并进入环境：

~~~bash
ssh <用户名>@<服务器地址>
conda activate infants
cd ~/Projects/Generation\ Learning
~~~

## 3. 构建完整82例的64³ condition

~~~bash
bash code/ultra/16b_64_latent_diffusion/run_build_dataset.sh
~~~

构建规则：

- lesion：128³ binary mask 使用 factor-2 max pooling，避免小病灶消失；
- foreground：128³ foreground mask 使用 factor-2 average pooling，并以0.25阈值二值化；
- foreground 的源 mask 严格复现冻结 Step14D Autoencoder：逐例 percentile normalization、128³
  center crop/pad、`image > -0.95`；percentile 从冻结 Autoencoder checkpoint 自动读取；
- 每行按 Step14D latent metadata 的 subject ID、split 和原始路径构建；
- 不复用旧的78例、16³ condition payload。

预期：

~~~text
[done] Step16B dataset PASS latents=(82, 2, 64, 64, 64) conditions=(82, 2, 64, 64, 64)
~~~

输出：

~~~text
code/ultra/16b_64_latent_diffusion/conditioned_dataset/
  step16b_conditioned_latents.pt
  step16b_conditions_only.pt
  conditioned_dataset_summary.json
  conditioned_metadata.csv
  condition_audit.csv
  AUDIT_PASS.txt
~~~

`step16b_conditioned_latents.pt` 约516 MB，供训练与完整审计；`step16b_conditions_only.pt` 约164 MB，
只含condition、metadata和fixed split，供采样使用。两者均采用临时文件完成写入后再原子替换，避免
中断写入破坏原有效文件。同步代码到服务器时不要覆盖或传输 `conditioned_dataset/`、`outputs/`、
`samples/`、`audit/` 等大结果目录。

如果目录已存在且确定要重新构建：

~~~bash
OVERWRITE=1 bash code/ultra/16b_64_latent_diffusion/run_build_dataset.sh
~~~

## 4. 运行独立数据 gate

~~~bash
bash code/ultra/16b_64_latent_diffusion/run_audit_dataset.sh

cat code/ultra/16b_64_latent_diffusion/audit/conditioned_dataset/dataset_audit_report.md
cat code/ultra/16b_64_latent_diffusion/audit/conditioned_dataset/AUDIT_PASS.txt
~~~

必须为 `PASS` 才能训练。重点应为：

~~~text
latent tensor    = [82,2,64,64,64]
condition tensor = [82,2,64,64,64]
split counts     = 56/10/16
unique subjects  = 82
lost lesion cases = []
flags             = []
~~~

## 5. GPU smoke

默认 smoke 使用 physical batch1、accumulation2、2个训练 batch、完整10例 validation：

~~~bash
RUN_NAME=step16b_smoke_c2s64 \
BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=2 \
BASE_CHANNELS=24 \
DEVICE=cuda \
bash code/ultra/16b_64_latent_diffusion/run_smoke.sh
~~~

预期输出：

~~~text
code/ultra/16b_64_latent_diffusion/outputs/step16b_smoke_c2s64/
  run_config.json
  latest.pt
  checkpoints/best.pt
  training_history.json
  training_summary.json
~~~

必须检查：

~~~bash
cat code/ultra/16b_64_latent_diffusion/outputs/step16b_smoke_c2s64/run_config.json
cat code/ultra/16b_64_latent_diffusion/outputs/step16b_smoke_c2s64/training_summary.json
~~~

确认：latent/condition shape正确、split为56/10/16、`test_used_for_training=false`、loss有限、
checkpoint生成且CUDA无OOM。

若 batch1 仍 OOM，先确认没有其他GPU进程，再用 `BASE_CHANNELS=16` 重新 smoke。不要降低
latent spatial shape；若最终使用 base16，正式训练也必须固定base16并在交接中记录。

## 6. 正式训练

smoke 使用base24成功时：

~~~bash
RUN_NAME=step16b_c2s64_bc24 \
EPOCHS=600 \
PATIENCE=60 \
BATCH_SIZE=1 \
GRADIENT_ACCUMULATION_STEPS=4 \
STEPS_PER_EPOCH=0 \
BASE_CHANNELS=24 \
LEARNING_RATE=0.0001 \
DEVICE=cuda \
bash code/ultra/16b_64_latent_diffusion/run_train.sh
~~~

这是新 run 的第一次正式启动，禁止设置 `RESUME=1`。同时必须保持 smoke 已验证的 physical
`BATCH_SIZE=1`；不能因为显存看似充足就直接改成未经 smoke 验证的 batch 4。

说明：

- physical batch = 1；effective batch = 4；
- AMP和activation checkpointing默认启用；
- EMA decay = 0.999；
- 每轮使用全部56例训练；
- val 使用固定10例和固定噪声；
- `latest.pt` 每轮更新，用于真实断点续训；
- `checkpoints/best.pt` 只按固定 validation weighted noise MSE 更新；
- test 16例不会进入训练或checkpoint selection。

中断后继续：

~~~bash
RUN_NAME=step16b_c2s64_bc24 \
EPOCHS=600 PATIENCE=60 \
BATCH_SIZE=1 GRADIENT_ACCUMULATION_STEPS=4 \
BASE_CHANNELS=24 DEVICE=cuda RESUME=1 \
bash code/ultra/16b_64_latent_diffusion/run_train.sh
~~~

这里的 `RESUME=1` 会读取 `latest.pt` 的模型、EMA、optimizer、scaler、epoch、history、DataLoader
shuffle 状态和 Python/NumPy/PyTorch/CUDA 随机状态，是真正的可复现断点续训，不是简单跳过。
恢复时还会严格检查模型结构、扩散日程、loss/optimizer、batch/accumulation、seed、fixed split
和 train-only normalization；任何不一致都会直接报错，避免悄悄改变实验条件。`EPOCHS` 和
`PATIENCE` 可以在中断后按需要延长，但其余训练合同必须保持一致。

## 7. 首次生成只使用 validation condition

正式训练完成后，先冻结 diffusion checkpoint，然后从 validation subject 014 生成1例：

~~~bash
DIFFUSION_CHECKPOINT=code/ultra/16b_64_latent_diffusion/outputs/step16b_c2s64_bc24/checkpoints/best.pt \
SAMPLE_NAME=step16b_val014_ddim50 \
SPLIT=val \
SUBJECT_IDS=014 \
SAMPLES_PER_CONDITION=1 \
DDIM_STEPS=50 \
GUIDANCE_SCALE=1.5 \
SEED=20260723 \
DEVICE=cuda \
bash code/ultra/16b_64_latent_diffusion/run_sample.sh
~~~

输出：

~~~text
code/ultra/16b_64_latent_diffusion/samples/step16b_val014_ddim50/
  sampled_latents.pt
  sampling_summary.json
  generated_mri/subject_014_rep_00.nii.gz
~~~

Sampler 默认禁止使用 test condition。只有 diffusion 的架构、checkpoint、DDIM steps、
guidance scale 和所有质量门槛在 validation 上冻结后，才可显式设置：

~~~text
SPLIT=test ALLOW_TEST=1
~~~

## 8. 生成结果评价顺序

1. 检查生成NIfTI shape、finite值和 `[-1,1]` 强度范围（这是 Autoencoder 归一化空间，不是物理 ADC 单位）；
2. 对比 condition mask 与生成病灶位置；
3. 检查边缘、高频纹理、振铃和解剖合理性；
4. 在 validation 上冻结 sampling settings；
5. 最后只运行一次 test generation；
6. 生成足够训练样本后，回到 Step18 更新 synthetic manifest 并重新做下游分割验证。

## 9. 禁止事项

- 禁止加载旧16³/32³ diffusion checkpoint；
- 禁止把16例 test 用于训练、early stopping、guidance选择或DDIM steps选择；
- 禁止使用旧 Step14B decoder；
- 禁止对 train/val/test 分别拟合 latent normalization；
- 禁止看到 test 结果后返回调模型或采样参数；
- 禁止在 condition audit FAIL 时继续训练。

## 10. 生成失败后的 latent manifold 与 decoder robustness 诊断

当 validation generation 在 guidance/DDIM 消融后仍失败，运行：

~~~bash
bash code/ultra/16b_64_latent_diffusion/run_latent_generation_diagnostic.sh
~~~

默认输入三组 subject 014 validation samples：

~~~text
step16b_val014_ddim50
step16b_val014_ddim50_g1p0
step16b_val014_ddim200_g1p0
~~~

诊断只使用56例train和10例validation作为参照，16例test不进入任何距离、阈值或决策。内容包括：

- sampled normalized/raw latent 的反归一化一致性；
- train、validation、sampled latent 的逐通道分布、极值、相关性、梯度和高频能量；
- average-pooled 16³和完整2×64³两种 generated→train nearest-neighbor距离；
- real validation→train 距离分布作为非泄漏参照；
- validation subject 014真实mu加入固定方向、0–0.2 train-std噪声后的冻结decoder稳定性；
- 每个扰动尺度的全局、foreground、lesion、boundary和gradient误差以及NIfTI/montage。

输出：

~~~text
code/ultra/16b_64_latent_diffusion/audit/latent_generation_step16b_v1/
  latent_generation_diagnostic.json
  latent_generation_diagnostic.md
  sample_manifold_distances.csv
  decoder_perturbation_metrics.csv
  decoder_robustness_axial.png
  decoder_perturbations/*.nii.gz
~~~

已有输出且确定要按同一固定合同重跑时才使用：

~~~bash
OVERWRITE=1 bash code/ultra/16b_64_latent_diffusion/run_latent_generation_diagnostic.sh
~~~
