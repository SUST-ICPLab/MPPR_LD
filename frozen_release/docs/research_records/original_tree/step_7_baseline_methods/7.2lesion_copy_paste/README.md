# Step 7.2 Lesion Copy-Paste Baseline

本文件夹实现研究流程中的 **7.2 病灶 copy-paste baseline**。它不是主生成模型，而是一个强 baseline：从真实 BONBID-HIE lesion mask 中提取真实病灶 patch，再按照第六步学习到的病灶先验，把病灶植入 pseudo-healthy target MRI，并同步生成 synthetic lesion mask。

## 科研设计原则

```text
1. donor lesion 来自真实专家 lesion mask
2. 默认只使用 train split，避免合成数据污染验证集或测试集
3. target 原始 lesion 先被 pseudo-healthy smoothing 替换
4. paste center 优先从第六步 lesion location heatmap 采样
5. donor lesion intensity 按 target 局部背景做均值和方差匹配
6. lesion 边缘使用 soft alpha blending 融合
7. 输出 mask 只包含新粘贴的 lesion，不混入 target 原始 lesion
8. 每个样本保存 copy_paste_plan，保证可复现
9. 每个样本生成 QC，检查体积、强度、mask 合法性和空间重叠
10. 默认采用严格无重叠策略；若严格搜索失败，样本应记为失败
```

## 默认输入

```text
data-new/BONBID_HIE/
  images/
  lesion_masks/
  metadata.csv

code/step_6_lesion_prior_modeling/outputs/
  lesion_case_features.csv
  lesion_component_features.csv
  generation_condition_config.json
  lesion_location_heatmap.npy
```

## 默认输出

```text
code/step_7_baseline_methods/7.2lesion_copy_paste/outputs/
  images/
  lesion_masks/
  synthetic_metadata.csv
  copy_paste_plan.csv
  qc_synthetic_cases.csv
  qc_summary.json
  qc_report.md
  run_config.json
```

## 运行方式

服务器上建议从项目根目录运行：

```bash
python code/step_7_baseline_methods/7.2lesion_copy_paste/build_lesion_copy_paste_baseline.py
```

只测试少量病例：

```bash
python code/step_7_baseline_methods/7.2lesion_copy_paste/build_lesion_copy_paste_baseline.py --limit-cases 5
```

打开详细进度提示：

```bash
python code/step_7_baseline_methods/7.2lesion_copy_paste/build_lesion_copy_paste_baseline.py --verbose
```

每个 target case 生成多个合成样本：

```bash
python code/step_7_baseline_methods/7.2lesion_copy_paste/build_lesion_copy_paste_baseline.py \
  --samples-per-case 2 \
  --seed 20260616
```

如需显式处理全部 split：

```bash
python code/step_7_baseline_methods/7.2lesion_copy_paste/build_lesion_copy_paste_baseline.py --splits all
```

## 进度提示

默认运行时会输出：

```text
[init] data_root=...
[init] step6_output_dir=...
[init] output_dir=...
[init] splits=train
[init] lesion location heatmap loaded
[init] target_cases=... total_samples=...
[cases] target=...
[progress] 1/82 synthetic=... pass=1
[done] target_cases=... synthetic_samples=... qc_pass=... output=...
```

使用 `--verbose` 后会额外输出每个样本的阶段：

```text
[sample 1] target=010 split=train seed=...
[stage] condition volume=... pattern=... hemisphere=...
[stage] donor subject=... component=... volume_mm3=...
[stage] load target and build pseudo-healthy image
[stage] load donor and crop lesion patch
[stage] paste center=... attempts=... used_heatmap=...
[qc] synthetic=... pass=... issues=...
```

这些提示方便你在服务器上判断任务是否仍在读取 NIfTI、选择 donor、寻找合法粘贴位置或写出 QC。

## 方法解释

### 默认策略

主 baseline 默认使用严格无重叠粘贴。只有在显式开启 `--use-relaxed-overlap-fallback` 时，脚本才会退回到最小重叠位置搜索。这个回退更适合做敏感性实验，不建议作为主结果。

### 1. 选择 donor lesion

脚本读取第六步的 `lesion_component_features.csv`，只使用通过 `passes_min_volume_filter` 的真实病灶组件。Donor component 会结合第六步的：

```text
volume_group
pattern
hemisphere / side
```

进行采样。脚本不会把 target case 自己的 lesion 作为 donor，降低同病例复制带来的信息泄漏。

### 2. 生成 pseudo-healthy target

由于当前没有严格健康对照 ADC，脚本对 target 原始 lesion 区域做局部平滑替换：

```text
pseudo_healthy = target image with original lesion region replaced by smoothed local background
```

这不是临床意义上的真实健康图像，但适合作为 copy-paste baseline 的可解释对照。

### 3. 选择植入位置

植入中心优先从第六步 `lesion_location_heatmap.npy` 采样，并根据 left / right / bilateral 条件限制半球位置。如果 heatmap 与当前 target image shape 不一致，脚本会自动退回到合法区域内均匀采样，并在 `copy_paste_plan.csv` 和 `qc_summary.json` 中记录 `used_heatmap`。

### 4. 强度匹配

Donor patch 不是直接粘贴，而是按局部背景做强度匹配：

```text
matched_patch = target_background_mean + (donor_patch - donor_background_mean) * target_background_std / donor_background_std
```

这样可以减少不同病例 ADC 强度归一化差异带来的突兀边界。

### 5. 边缘融合

脚本对 lesion mask 做 Gaussian smoothing 得到 alpha mask：

```text
synthetic = alpha * matched_donor_patch + (1 - alpha) * target_pseudo_healthy
```

输出 lesion mask 仍保持二值标签，保证后续分割训练或生成模型评估的标签明确。

## QC 检查

`qc_synthetic_cases.csv` 和 `qc_report.md` 会检查：

```text
1. synthetic image 是否全部 finite
2. synthetic mask 是否 binary
3. pasted lesion 是否为空
4. pasted lesion volume 是否接近 donor component
5. image intensity std 是否异常
6. paste 是否与 target 原 lesion 区域重叠
7. paste location 是否使用 heatmap
8. placement 尝试次数是否异常偏高
```

默认阈值：

```text
pasted_volume_ratio: 0.50 - 1.75
image_std_ratio: 0.35 - 3.00
max_original_lesion_overlap: 0.0
finite_ratio: 1.0
```

对严格 baseline 来说，`placement_mode` 应优先保持 `strict_no_overlap`。只有在显式启用 fallback 的敏感性实验中，才允许出现 `relaxed_overlap_fallback`。

如果 QC fail，先查看 `qc_report.md` 中列出的失败样本，再决定是否排除样本或调整参数。

## 后续用途

这个 baseline 可用于比较：

```text
真实训练集
传统增强训练集
copy-paste 合成训练集
后续 lesion-conditioned generation 训练集
```

如果 copy-paste 比传统增强更强，但仍存在融合不自然、空间先验不完整或分布受限，就能更清楚地说明主算法中 lesion-conditioned generation 的必要性。
