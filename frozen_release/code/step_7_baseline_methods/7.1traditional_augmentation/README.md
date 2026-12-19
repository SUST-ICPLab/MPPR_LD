# Step 7.1 Traditional Data Augmentation Baseline

本文件夹实现研究流程中的 **7.1 传统数据增强 baseline**。

目的不是生成新的医学分布，而是作为对照实验：验证普通增强是否足以缓解 BONBID-HIE 脑损伤样本不足问题。

## 输入

默认读取：

```text
data-new/BONBID_HIE/
  images/
  lesion_masks/
  metadata.csv
```

并优先读取第六步输出：

```text
code/step_6_lesion_prior_modeling/outputs/lesion_case_features.csv
```

这样可以默认排除 `no_lesion`，并保留 `volume_group / injury_severity / pattern` 等病灶先验标签。

## 增强方法

脚本实现了你列出的传统增强：

```text
rotation
flip
scaling
elastic deformation
intensity shift
Gaussian noise
Gaussian blur
gamma correction
```

其中：

```text
image 使用线性插值
lesion mask 使用最近邻插值
空间变换同步作用于 image 和 lesion mask
强度变换只作用于 image
mask 最后重新二值化
```

## 输出

默认输出到：

```text
code/step_7_baseline_methods/traditional_augmentation/outputs/
  images/
  lesion_masks/
  augmentation_plan.csv
  augmented_metadata.csv
  qc_augmented_cases.csv
  qc_summary.json
  qc_report.md
```

## 运行方式

你可以自己运行：

```powershell
python code\step_7_baseline_methods\traditional_augmentation\build_traditional_augmentation_baseline.py
```

如果普通 `python` 不可用，可以使用 Codex 内置 Python 路径：

```powershell
& 'python' code\step_7_baseline_methods\traditional_augmentation\build_traditional_augmentation_baseline.py
```

需要依赖：

```text
numpy
scipy
nibabel
```

## 推荐参数

默认每个病例生成 2 个增强样本：

```powershell
python code\step_7_baseline_methods\traditional_augmentation\build_traditional_augmentation_baseline.py `
  --variants-per-case 2 `
  --seed 20260615
```

如果只想测试少量病例：

```powershell
python code\step_7_baseline_methods\traditional_augmentation\build_traditional_augmentation_baseline.py --limit 3
```

如果要复用同一个增强计划：

```powershell
python code\step_7_baseline_methods\traditional_augmentation\build_traditional_augmentation_baseline.py --reuse-plan
```

## 科学性和合理性检验

脚本会自动生成 QC 报告，检查：

```text
1. augmented image 是否有 NaN / Inf
2. augmented mask 是否仍然是 binary mask
3. image 和 mask shape 是否保持一致
4. lesion volume ratio 是否过大或过小
5. image intensity std ratio 是否异常
6. lesion mask 是否被增强变换裁没
7. lesion component number 是否明显改变
```

默认 QC 阈值：

```text
lesion_volume_ratio: 0.65 - 1.35
image_std_ratio: 0.35 - 3.00
finite_ratio: 1.0
```

如果 `qc_report.md` 里出现失败项，不一定代表代码错误，而是说明某些增强参数对个别病例过强。可以通过降低以下参数修正：

```text
--max-rotation-deg
--elastic-alpha
--min-scale / --max-scale
--max-blur-sigma
--max-noise-std
```

## 为什么这样设计

传统增强必须保持 image 和 lesion mask 的空间一致性，所以所有几何变换都成对执行。mask 使用最近邻插值，是为了避免病灶标签被插值成非整数。强度增强只作用于 image，是为了不改变病灶标签。

这个 baseline 的科学问题是：

```text
如果只对真实病灶样本做传统增强，是否能提高下游病灶分割 / 分类 / 生成模型训练效果？
```

如果传统增强效果有限，就能为后续 lesion prior bank、copy-paste baseline 和 lesion-conditioned generation 提供必要性依据。
