# Step 6: Lesion Prior Modeling（第六步：病灶先验建模）

这个文件夹对应研究流程里的第 6 步：从 BONBID-HIE 的真实 lesion mask 中统计病灶的空间、形态和强度规律，并生成后续可控生成模型可以读取的 `Lesion Prior Bank`。

## 这一步做什么

脚本 `build_lesion_prior_bank.py` 默认读取：

```text
data-new/BONBID_HIE/
  images/
  lesion_masks/
  metadata.csv
```

它会输出：

```text
code/step_6_lesion_prior_modeling/outputs/
  lesion_case_features.csv
  lesion_component_features.csv
  lesion_prior_bank.json
  generation_condition_config.json
  qc_report.csv
  qc_report.md
  summary.json
  lesion_location_heatmap.npy
  lesion_location_heatmap.nii.gz
  figures/
    lesion_location_heatmap_projection.png
    lesion_volume_distribution.png
    lesion_number_distribution.png
```

## 运行方式

当前 Codex 内置 Python 路径示例：

```powershell
& 'python' code\step_6_lesion_prior_modeling\build_lesion_prior_bank.py
```

如果你自己的 Python 已安装 `numpy`，也可以直接：

```powershell
python code\step_6_lesion_prior_modeling\build_lesion_prior_bank.py
```

## 代码方法解释

1. 读取病例  
   代码优先读 `data-new/BONBID_HIE/metadata.csv`，拿到每个病例的 `image_path` 和 `mask_path`。如果没有 metadata，就从 `images/` 和 `lesion_masks/` 自动配对。

2. 读取 NIfTI  
   为了避免当前环境缺少 `nibabel` 时跑不起来，脚本内置了轻量 NIfTI-1 读取器，可以直接读取 `.nii.gz` 的 header、shape、spacing 和体素数据。

3. 病灶体积统计  
   对 lesion mask 中大于 0 的体素计数，并乘以 voxel spacing 得到 `lesion_volume_mm3` 和 `lesion_volume_ml`。

4. 病灶数量统计  
   对 3D lesion mask 做 connected components，默认使用 26 邻域，把相连的病灶视为同一个病灶。脚本会保存 `raw_lesion_number`，同时默认使用 `--min-component-volume-mm3 10` 过滤非常小的碎片，得到更适合生成先验的 `lesion_number`。

5. 位置热图  
   把所有病例的二值 lesion mask 累加，再除以病例数，得到每个体素出现病灶的概率。输出为 `.npy` 和 `.nii.gz`，还会生成三方向最大投影 PNG。

6. 左右半球分布  
   由于你的预处理已经统一到 128×128×128，脚本用 x 轴中线粗略区分 left / right / bilateral。默认要求左右两侧各至少包含 5% 的 lesion voxels 才判为 bilateral，避免极少量跨中线碎片导致误判。这个结果适合做生成先验和统计分析，但论文中建议说明它依赖预处理后的空间方向。

7. focal / multifocal / diffuse  
   单个过滤后连通病灶通常归为 `focal`；多个过滤后连通病灶归为 `multifocal`；如果病灶占脑区代理体积比例较高，或 large lesion 同时呈现双侧分布、较大切片跨度、多发组件等特征，则归为 `diffuse`。这比单纯按体积判断更接近 HIE 弥漫性损伤的使用场景。

8. mild / moderate / severe  
   脚本按非空病例总病灶体积的 33% 和 67% 分位数自动分成 small / medium / large，并对应 mild / moderate / severe。这样不需要手工指定阈值，能适应当前数据分布。空 mask 会单独归为 `no_lesion`，不会再被误认为 mild。

9. MRI / ADC 病灶强度分布  
   对 image 中 lesion mask 内的强度做 mean、std、5%、50%、95% 分位数统计。BONBID-HIE 当前 metadata 里 `image_type` 是 ADC，因此输出列名使用 `lesion_adc_*`。

10. 脑室和白质关系  
   BONBID-HIE 当前只有 lesion mask，没有配套 tissue mask，所以默认这部分为空。如果后续你有同空间的组织分割，可以加入：

```powershell
python code\step_6_lesion_prior_modeling\build_lesion_prior_bank.py `
  --tissue-mask-dir path\to\matched_tissue_masks `
  --ventricle-labels 4,5 `
  --white-matter-labels 2
```

脚本会计算 lesion 到脑室/白质的最近距离，以及 lesion 与这些组织标签的重叠比例。

## Lesion Prior Bank 的作用

`lesion_prior_bank.json` 会把真实病例按下列先验类别组织起来：

```text
small_lesion
medium_lesion
large_lesion
single_lesion
multi_focal_lesion
bilateral_lesion
periventricular_lesion
diffuse_lesion
mild_injury
moderate_injury
severe_injury
no_lesion
```

后续做可控生成时，可以先从这个 bank 里采样一个条件，例如 `multi_focal_lesion + moderate_injury + bilateral_lesion`，再把对应的体积范围、病灶数量、左右分布、空间热图和强度统计作为生成模型的控制条件。

## Generation Condition Config

`generation_condition_config.json` 是给下一步生成模型或 Copy-Paste baseline 直接读取的采样配置。它包含：

```text
volume_group_probability
injury_severity_probability
pattern_probability
hemisphere_probability
lesion_volume_mm3 ranges
lesion_number ranges
ADC intensity ranges
component shape ranges
conditional_sampling by volume_group / pattern / hemisphere
```

也就是说，下一步不一定要手写采样规则，可以直接从这个 JSON 中读取条件分布。

## QC Report

`qc_report.csv` 和 `qc_report.md` 会自动列出训练前值得人工确认的病例，例如：

```text
empty_mask
very_large_lesion
high_lesion_number
large_single_component
many_small_components_filtered
```

这些不是错误，而是提醒：这些病例可能需要在生成模型里作为 diffuse / severe / no_lesion 等特殊条件处理。

## 当前默认阈值

```text
--min-component-volume-mm3 10
--bilateral-min-fraction 0.05
--diffuse-min-lesion-fraction 0.03
--diffuse-min-slice-span-fraction 0.35
--diffuse-min-lesion-number 10
--small-quantile 0.33
--large-quantile 0.67
--qc-large-lesion-ml 100
--qc-high-lesion-number 50
```

这些阈值偏保守，适合先进入下一步生成模型。如果后面你发现小病灶生成不足，可以把 `--min-component-volume-mm3` 调低；如果 bilateral 病例过多，可以把 `--bilateral-min-fraction` 调高到 0.10。
