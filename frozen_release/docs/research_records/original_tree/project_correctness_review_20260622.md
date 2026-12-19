# 科研项目正确性与合理性检查报告

检查时间：2026-06-22

## 总体结论

当前课题主线是合理的：先建立 BONBID-HIE 新生儿 HIE/脑损伤数据基础，再完成 lesion prior、传统增强、copy-paste baseline、3D VAE、unconditional latent diffusion，最后推进到 lesion-conditioned latent diffusion。这个路线能支撑“从不可控生成到病灶条件可控生成”的论文叙事。

但当前项目还不能表述为“完整模型已经训练完成”。更准确的状态是：

```text
Step 6: lesion prior 统计完成
Step 7.1: 传统增强 baseline 完成，有 QC
Step 7.2: copy-paste baseline 完成，但 QC 有失败样本
Step 8: 3D VAE 完成正式训练和评估
Step 9: unconditional latent diffusion 有 checkpoint 与采样结果，但 Windows 工程中缺少完整 training_history
Step 10: lesion-conditioned latent diffusion 代码、数据构建、smoke 训练、采样验证完成；正式 1000 epoch 长训尚未完成
Step 11: anatomy/brain-mask condition 尚未开始
Step 12: lesion-aware attention / counterfactual pair generation 尚未开始
```

## 主要问题

### P1. workflow 文档当前不可作为可靠进度依据

文件：[research_workflow.md](<PROJECT_ROOT>/code/research_workflow.md)

该文件内容出现中文乱码，虽然能隐约看出原始结构，但已经不适合直接作为论文、开题或阶段汇报依据。更重要的是，它仍是完整蓝图式规划，没有明确区分“已经完成”“已验证但未正式长训”“后续步骤”。

建议：保留原文件备份，后续以 [research_workflow_current.md](<PROJECT_ROOT>/code/research_workflow_current.md) 作为当前版本。

### P1. Step 10 不应写成“完整模型已完成”

文件：[STEP_10_STATUS.md](<PROJECT_ROOT>/code/step_10_lesion_conditioned_latent_diffusion/STEP_10_STATUS.md)

Step 10 已经完成的是 lesion-conditioned MVP：`z_t + lesion mask -> predicted noise`。这在科研上是关键进展，但还不是完整模型。完整模型还需要 anatomy condition、lesion-aware attention、counterfactual pair generation。

论文/汇报建议表述：

```text
已完成 lesion-conditioned latent diffusion MVP，并完成数据构建、smoke training 与端到端采样验证。
下一步进行正式长训，并在此基础上加入 anatomy condition。
```

### P2. BONBID-HIE 总样本数和 latent 训练样本数不一致

数据检查结果：

```text
data-new/BONBID_HIE/metadata.csv: 82 cases
code/step_9_latent_diffusion/latent_dataset/latent_metadata.csv: 78 cases
code/step_10_lesion_conditioned_latent_diffusion/lesion_conditioned_dataset/lesion_condition_metadata.csv: 78 cases
```

metadata 中存在但 latent 数据集中缺失的 subject：

```text
001, 002, 302, 436
```

这不阻塞当前实验，但论文和报告必须统一口径：当前 Step 9/10 实验使用 78 个 BONBID-HIE train cases。若最终要写 82 例，需要重新构建 latent dataset 并解释这 4 例为何被排除或补齐。

### P2. Step 9 采样结果存在，但训练日志在当前 Windows 工程中不完整

文件：

```text
code/step_9_latent_diffusion/outputs/run_config.json
code/step_9_latent_diffusion/outputs/best.pt
code/step_9_latent_diffusion/samples/uncond_ldm_bs8_mc64_best/
```

Step 9 有 checkpoint、normalization、采样结果和 montage，但 run 子目录中没有 `training_history.json`。此外，采样配置里记录的是 Linux 路径：

```text
<PROJECT_ROOT>/...
```

这说明结果可能从另一台机器或路径迁移过来。科研上可以接受，但需要补齐训练日志或在报告中说明“checkpoint 与采样结果已保留，训练历史未同步到当前 Windows 工作区”。

### P2. Step 7.2 copy-paste baseline 有明显失败比例

文件：[qc_summary.json](<PROJECT_ROOT>/code/step_7_baseline_methods/7.2lesion_copy_paste/outputs/qc_summary.json)

结果：

```text
total_synthetic_samples: 78
qc_pass: 64
qc_fail: 14
```

失败原因是找不到非重叠粘贴位置。这不是坏事，反而能支持论文里“copy-paste baseline 局限明显”的论点。但不要把 copy-paste 描述成高质量可控生成，只能作为弱 baseline。

### P3. Step 8 VAE 评估样本数偏少

文件：[vae_evaluation_summary.json](<PROJECT_ROOT>/code/step_8_3d_vae/step8-success-best-output/evaluation/vae_evaluation_summary.json)

VAE 训练本身完成 500 epoch，指标较好：

```text
best_epoch: 304
best_val_loss: 0.032061
mae_mean: 0.044136
ssim3d_global_mean: 0.978309
foreground_dice_mean: 0.990567
lesion_contrast_preservation_ratio_mean: 1.065401
```

但 reconstruction evaluation 只看到 4 对样本。建议后续正式报告扩展到全验证集或至少更多病例，尤其覆盖小病灶、中等病灶、大病灶。

## 科研路线合理性判断

合理部分：

```text
1. 用 BONBID-HIE 作为主病灶生成数据集是合理的。
2. 不强行把课题限定为早产儿 PWML 是正确的。
3. 先做 lesion prior 与 baseline，再上 latent diffusion，顺序合理。
4. 先完成 lesion-conditioned MVP，再加入 anatomy condition，比先做复杂完整模型更稳。
5. 使用 frozen VAE latent space 训练 diffusion，算力和数据量上更现实。
```

需要收敛的部分：

```text
1. 当前阶段不要宣称 anatomy + lesion 完整条件模型已经完成。
2. 不要过早使用“因果反事实”强表述，应使用 synthetic counterfactual / lesion effect map。
3. Step 10 的评价不能只看 noise MSE，需要看病灶区域生成是否受 mask 控制。
4. 后续需要补下游验证，否则“有助于科研成功/医学任务提升”的论证还不闭环。
```

## 当前最推荐的下一步

```text
1. 对 Step 10 做正式长训：1000 epoch, batch 8, model_channels 64, timesteps 1000。
2. 用多个 lesion condition 采样，每个 condition 采 4-8 个样本。
3. 做 Step 9 vs Step 10 对比图：无条件样本、输入 lesion mask、条件生成样本。
4. 设计 lesion controllability 指标：lesion region intensity shift、mask 内外差异、非病灶区域稳定性。
5. 等 Step 10 证明有效后，再进入 Step 11：brain mask / foreground mask / coarse anatomy condition。
```

## 当前 workflow 是否符合进度

不完全符合。原因不是科研方向错，而是文档状态不对：

```text
1. 原 workflow 文件乱码。
2. 原 workflow 是最终蓝图，不是当前进度表。
3. 原 workflow 中 anatomy condition 的优先级和当前实际推进顺序不一致。
4. 当前实际进度应是：Step 9 已完成 baseline，Step 10 MVP 已实现但未正式长训。
```

已经补充当前进度对齐版 workflow：

```text
code/research_workflow_current.md
```
