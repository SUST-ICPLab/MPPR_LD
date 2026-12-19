# Step20 生成参数评估与全新配对 MRI 导出

## 1. 任务定位

本分支在 Step18 `PASS_MAINLINE_CLOSED` 后独立运行，不修改 Step14D、Step16C、Step16D 或 Step18 的冻结结论。它只评估推理阶段可以安全改变的四个参数：

- Stage1 DDIM steps；
- Stage1 classifier-free guidance；
- Stage2 DDIM steps；
- Stage2 classifier-free guidance。

训练容量、训练学习率、checkpoint、autoencoder、预处理、精度和下游 test 均不参加本参数扫描。改变这些内容将构成新的训练研究，而不是推理参数评估。

参数研究只读取固定的 56 个 Step16D train conditions，不读取 Step18 的 16 例 test，也不使用任何下游分割指标选择参数。

## 2. 新数据集含义

正式导出包含：

```text
112 lesion_conditioned MRI + 112 lesion_null MRI = 224 MRI
```

每个 56 个训练条件使用两个全新的采样 seed 生成两个变体。新 seed 与 Step16D 正式导出的 seed、参数评估 seed 均不重复。

有病灶样本同步导出二值病灶 mask。该 mask 是生成 MRI 时使用的条件标注，不是模型事后预测出的分割，也不是模型新生成的病灶几何。无病灶样本配有严格全零 mask。`lesion_null` 是模型的反事实无病灶生成能力，不等同于已经由真实无病灶 ADC 队列验证过的临床健康分布。

## 3. 服务器同步要求

上传整个目录：

```text
code/ultra/20_generation_parameter_evaluation/
```

同时确认服务器存在路线一闭合文件：

```text
code/ultra/18_downstream_validation/evaluation/step18_primary_step16c_final_closure/STEP18_FINAL_CLOSURE.json
```

以及原有 Step16D protocol、formal gate、Step16C checkpoints、Step14D checkpoint 和 train/validation latent payload。

安装依赖并赋予入口执行权限：

```bash
cd ~/Projects/Generation\ Learning
pip install -r code/ultra/20_generation_parameter_evaluation/requirements.txt
chmod +x code/ultra/20_generation_parameter_evaluation/*.sh
```

## 4. 可选 smoke

Smoke 使用独立协议和独立输出，不能作为科研结论。它仍会跑完整 13 个候选，但只使用 4 个训练条件：

```bash
python code/ultra/20_generation_parameter_evaluation/scripts/register_parameter_study.py \
  --screen-subjects 4 \
  --sample-batch-size 1 \
  --output-path code/ultra/20_generation_parameter_evaluation/protocol/STEP20_PARAMETER_STUDY_SMOKE.json \
  --study-dir code/ultra/20_generation_parameter_evaluation/evaluation/step20_parameter_study_smoke \
  --parameter-gate code/ultra/20_generation_parameter_evaluation/evaluation/step20_parameter_study_smoke/PARAMETER_SELECTION_GATE.json \
  --new-dataset-dir code/ultra/20_generation_parameter_evaluation/outputs/step20_new_synthetic_smoke \
  --new-dataset-audit-dir code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_smoke_audit \
  --new-dataset-gate code/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_smoke_audit/NEW_SYNTHETIC_SET_GATE.json
```

```bash
python code/ultra/20_generation_parameter_evaluation/scripts/run_parameter_study.py \
  --protocol code/ultra/20_generation_parameter_evaluation/protocol/STEP20_PARAMETER_STUDY_SMOKE.json \
  --output-dir code/ultra/20_generation_parameter_evaluation/evaluation/step20_parameter_study_smoke \
  --sample-batch-size 1 \
  --device cuda
```

看到 `[done]` 后即可确认工程链。不要给 smoke 记录 PASS gate，也不要用 smoke 结果选正式参数。

## 5. 正式第一步：注册参数研究

当前工作区已经完成正式注册，并生成 `protocol/STEP20_PARAMETER_STUDY.json`。如果你上传的是整个 Step20 目录，服务器应先执行：

```bash
sha256sum code/ultra/20_generation_parameter_evaluation/protocol/STEP20_PARAMETER_STUDY.json
```

必须得到：

```text
1A00D5D56B6041A49E7DDCFD94D15BCFB01748080CBBB9F72BD12397C3F1E657
```

哈希一致时跳过本节注册命令，直接进入第 6 节。不可变协议已经存在时再次运行注册脚本会拒绝覆盖，这是预期行为。

仅当服务器没有同步本地已注册协议时，才可以在所有实现文件完全一致的前提下执行以下注册命令：

```bash
cd ~/Projects/Generation\ Learning

SCREEN_SUBJECTS=8 \
SAMPLE_BATCH_SIZE=1 \
bash code/ultra/20_generation_parameter_evaluation/run_register_parameter_study.sh
```

注册结果：

```text
code/ultra/20_generation_parameter_evaluation/protocol/STEP20_PARAMETER_STUDY.json
```

注册后协议不可覆盖。若注册失败，应修复证据路径或哈希，禁止通过删除检查来绕过。

## 6. 正式第二步：运行参数评估

```bash
DEVICE=cuda \
SAMPLE_BATCH_SIZE=1 \
DISTANCE_BATCH_SIZE=4 \
bash code/ultra/20_generation_parameter_evaluation/run_parameter_study.sh
```

研究设计为 13 个候选 × 8 个病灶体积分层 train conditions × 2 个 Stage1 checkpoint × 2 个 lesion states，共 416 个解码样本。所有候选使用共同随机数，候选之间的差异主要来自采样参数而不是噪声偶然性。

完成后必须检查：

```text
evaluation/step20_parameter_study_v1/parameter_candidate_summary.csv
evaluation/step20_parameter_study_v1/parameter_sample_metrics.csv
evaluation/step20_parameter_study_v1/PARAMETER_STUDY_SUMMARY.json
evaluation/step20_parameter_study_v1/montages/<candidate_id>/axial.png
evaluation/step20_parameter_study_v1/montages/<candidate_id>/coronal.png
evaluation/step20_parameter_study_v1/montages/<candidate_id>/sagittal.png
```

只有 `numeric_pass=1` 的候选可以选择。脚本不会自动宣布“最佳参数”，因为 manifold、support、gradient 和 condition response 只是代理指标，不能替代人工三视图判断。若其他候选没有明确质量优势，应保留已验证的 `baseline`：Stage1 DDIM100/CFG1.5，Stage2 DDIM100/CFG1.0。

## 7. 正式第三步：人工参数 gate

先把 `parameter_candidate_summary.csv`、`PARAMETER_STUDY_SUMMARY.json` 和全部 39 张 montage 同步回本地检查。选定一个 `numeric_pass=1` 的候选后运行。下面以 `baseline` 为示例，必须把 reviewer 和 note 改成真实内容：

```bash
python code/ultra/20_generation_parameter_evaluation/scripts/record_parameter_gate.py \
  --decision PASS \
  --candidate-id baseline \
  --reviewer "Jackey" \
  --note "逐候选检查全部三视图；baseline在脑轮廓、内部结构、病灶局部响应和伪影方面最稳定。" \
  --all-candidates pass \
  --anatomy pass \
  --lesion-fidelity pass \
  --null-fidelity pass \
  --artifacts pass
```

如果任一审查项失败，使用 `--decision FAIL` 和对应的 `fail`，停止正式导出。

## 8. 正式第四步：生成全新配对数据集

参数 gate 为 PASS 后运行：

```bash
DEVICE=cuda \
SAMPLE_BATCH_SIZE=1 \
bash code/ultra/20_generation_parameter_evaluation/run_export_new_set.sh
```

输出目录：

```text
outputs/step20_new_synthetic_v1/images/lesion_conditioned/
outputs/step20_new_synthetic_v1/images/lesion_null/
outputs/step20_new_synthetic_v1/annotations/lesion_conditioned/
outputs/step20_new_synthetic_v1/annotations/lesion_null/zero_mask_128.nii.gz
outputs/step20_new_synthetic_v1/dataset_manifest.csv
outputs/step20_new_synthetic_v1/dataset_qc.csv
outputs/step20_new_synthetic_v1/new_synthetic_latents.pt
outputs/step20_new_synthetic_v1/sampling_config.json
```

此时 `qc_pass=0` 是预期状态，表示尚未经过独立审计，不代表生成失败。

## 9. 正式第五步：独立数值与三视图审计

```bash
DEVICE=cuda \
DISTANCE_BATCH_SIZE=4 \
bash code/ultra/20_generation_parameter_evaluation/run_audit_new_set.sh
```

必须看到：

```text
NUMERIC_PASS_REQUIRES_VISUAL_REVIEW
```

若为 `NUMERIC_FAIL`，查看：

```text
evaluation/step20_new_synthetic_v1_audit/NEW_SYNTHETIC_AUDIT_SUMMARY.json
```

审计会检查有限值、Q 子空间、low preservation、train/validation 导出的 manifold 与记忆化下限、配对病灶响应、图像强度、梯度、anatomical support、mask 二值性、标注语义、文件哈希、56 个训练来源覆盖及 test 隔离。

## 10. 正式第六步：最终人工数据集 gate

逐页检查以下目录的 21 张 montage，覆盖 56 个条件、两个变体、有病灶/无病灶分支和三个平面：

```text
evaluation/step20_new_synthetic_v1_audit/montages/
```

确认 mask 与病灶局部一致、无病灶分支无明显残余病灶、脑轮廓和内部结构合理且无系统伪影后记录：

```bash
python code/ultra/20_generation_parameter_evaluation/scripts/record_new_dataset_gate.py \
  --decision PASS \
  --reviewer "Jackey" \
  --note "逐页检查全部21张三视图；224例均未见阻断性结构伪影，病灶条件和对应mask对齐，无病灶分支无明显残余病灶。" \
  --all-pages pass \
  --anatomy pass \
  --lesion-alignment pass \
  --null-fidelity pass \
  --artifacts pass
```

最终可使用的数据清单是：

```text
evaluation/step20_new_synthetic_v1_audit/FINAL_DATASET_MANIFEST.csv
```

只有 `NEW_SYNTHETIC_SET_GATE.json` 为 `PASS` 且 `FINAL_DATASET_MANIFEST.csv` 中 224 行全部 `qc_pass=1`，这组新数据才允许进入后续独立实验。

## 11. 科学边界

- Step20 不能改变 Step18 已锁定的“当前 28 个合成样本未提高 Dice 且 recall 下降”结论。
- 参数选择不得查看 Step18 test 或下游分割结果。
- 新 seed 保证随机 realization 不同，但条件解剖和病灶 mask 仍来自固定 56 个 train sources。
- 要生成全新的病灶位置、形状和大小，需要另建病灶 mask 生成模型及独立解剖合法性审计；当前模型不具备该声明。
- 要声明真实无病灶早产儿 ADC 分布，需要真实无病灶 ADC 队列验证；`lesion_null` 只能表述为条件反事实生成。
