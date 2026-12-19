# 第六步合理性检查与下一步建议

## 当前结论

第六步“病灶先验建模”整体是合理的，可以作为下一步生成模型或 Copy-Paste baseline 的条件来源。

本次脚本已经从 `data-new/BONBID_HIE` 中统计：

```text
病例数：83
原始连通病灶组件数：1014
过滤后连通病灶组件数：968
空病灶病例：1 例，subject_id = 458
```

过滤规则：

```text
min_component_volume_mm3 = 10
bilateral_min_fraction = 0.05
diffuse_min_lesion_fraction = 0.03
diffuse_min_slice_span_fraction = 0.35
diffuse_min_lesion_number = 10
```

也就是说，小于 10 mm3 的连通组件仍然保存在 `lesion_component_features.csv`，但不会参与 `lesion_number` 和 prior bank 的单发/多发判断。

## 为什么这些修改是必要的

### 1. 空 mask 不能当成 mild lesion

原先 `458` 的 lesion volume 是 0，如果直接按体积分位数分类，会被错误分到 `small / mild / focal`。现在它被单独归为：

```text
volume_group = no_lesion
injury_severity = no_lesion
pattern = no_lesion
hemisphere = no_lesion
```

这样后续模型不会把“无病灶”误学成“轻度病灶”。

### 2. very small components 不应主导 lesion number

真实标注中可能存在很小的点状病灶，也可能存在重采样后的碎片。直接把所有连通域都计入病灶数量，会让 multifocal prior 偏碎。

现在输出两列：

```text
raw_lesion_number
lesion_number
```

其中 `raw_lesion_number` 是全部连通域数量，`lesion_number` 是过滤小于 10 mm3 组件后的数量。后续模型建议优先使用 `lesion_number`。

### 3. bilateral 判断需要比例阈值

只要左右半球各有 1 个体素就判 bilateral 太敏感。现在要求左右两侧各至少占 lesion voxels 的 5%，才判为 bilateral。

### 4. diffuse 判断需要组合证据

现在 diffuse 不再只由体积决定，而是结合：

```text
lesion_fraction_of_brain_proxy
slice_span_fraction
bilateral
lesion_number
volume_group
```

这样可以减少“体积较大但形态局灶”的病例被误放入 diffuse prior。

## 当前结果是否可信

可信的部分：

```text
lesion volume distribution
lesion number distribution
lesion location heatmap
left / right / bilateral rough distribution
focal / multifocal / diffuse pattern
mild / moderate / severe volume-based grouping
ADC intensity statistics inside lesion
```

需要谨慎解释的部分：

```text
mild / moderate / severe 目前是 volume-based grouping，不是临床评分
left / right / bilateral 依赖预处理后的 x-axis 中线
ADC intensity 是 z-score 归一化后的强度，不是原始 ADC 物理值
lesion-to-ventricle distance 目前未完成，因为没有同空间 tissue mask
lesion-to-white-matter relationship 目前未完成，因为没有同空间 tissue mask
```

## 下一步建议

进入下一步时，建议先使用这些条件作为生成控制变量：

```text
volume_group: small / medium / large
lesion_number: single / multifocal
hemisphere: left / right / bilateral
pattern: focal / multifocal / diffuse
injury_severity: mild / moderate / severe
location_prior: lesion_location_heatmap.nii.gz
intensity_prior: lesion_adc_mean / lesion_adc_p50 / lesion_adc_p95
```

不建议马上使用：

```text
periventricular_lesion
lesion_to_ventricle_distance_mm
lesion_to_white_matter_distance_mm
lesion_white_matter_overlap_fraction
```

这些需要等 tissue mask 或脑室/白质标签配准完成后再加入。

## 用于下一步的推荐输入文件

```text
outputs/lesion_prior_bank.json
outputs/lesion_case_features.csv
outputs/lesion_component_features.csv
outputs/lesion_location_heatmap.nii.gz
outputs/lesion_location_heatmap.npy
outputs/generation_condition_config.json
outputs/qc_report.csv
outputs/qc_report.md
```

其中 `lesion_prior_bank.json` 适合做条件采样；`lesion_case_features.csv` 适合训练时读取病例级 metadata；`lesion_component_features.csv` 适合做 Copy-Paste lesion patch 或 shape sampling；`lesion_location_heatmap` 适合约束病灶生成位置。

`generation_condition_config.json` 可以直接作为下一步生成模型的条件采样配置；`qc_report.csv` 和 `qc_report.md` 用于记录空 mask、超大病灶、高病灶数量等需要人工确认的病例。
