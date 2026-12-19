# 顶刊补充审计结果（2026-08-04）

## 1. Step20 数值文件审计

```text
status=PASS_NUMERIC_REQUIRES_VISUAL_REVIEW
samples=224
errors=[]
shape=128^3 for 224/224
finite_fail=0
paired_metrics_authorized=false
```

该结果只证明 NIfTI 文件、尺寸、有限值和 annotation 语义完整，不证明生成真实性。

## 2. 分布代理指标

真实参考为 56 例 BONBID train-only；合成为 224 例和 112 例 lesion-conditioned 子集。特征为确定性的 3D pooled voxel/histogram/gradient proxy，不是临床感知 embedding。

### 全部 224 张

```text
fid_proxy=239.76377969264098
mmd_rbf_proxy=0.25714043366353057
real_diversity_median=19.7936334196228
synthetic_diversity_median=11.99641405863452
synthetic/real diversity=60.6%
```

### 112 张 lesion-conditioned

```text
fid_proxy=239.01144162918462
mmd_rbf_proxy=0.2446696853483079
real_diversity_median=19.7936334196228
synthetic_diversity_median=12.10972763388618
synthetic/real diversity=61.2%
```

conditioned-only 与全部样本几乎一致，说明低多样性不是 lesion-null 混合单独造成的。

### 来源内/来源间分解

```text
sources=56
variants_per_source=2
within_source_variant_distance_median=1.2076572408157364
source_centroid_diversity_median=12.013880053291613
real_diversity_median=19.7936334196228
centroid/real diversity=60.7%
```

解释：同一来源两个随机变体相互接近，而 56 个来源质心之间的覆盖仍只有真实数据的约 60.7%。这支持“生成分布存在收缩”的诊断，但由于是 proxy feature，不能单独写成临床真实性失败；正式论文应使用冻结 3D 医学自监督 encoder 复核。

## 3. Counterfactual 条件响应

对每个 train-only 来源、每个 variant 配对比较 `lesion_conditioned` 与 `lesion_null`，共 112 对、56 个唯一来源。conditioning annotation 明确是条件 mask，不是模型预测 segmentation。

```text
pairs=112
unique_sources=56
bootstrap=10000
lesion_abs_delta_median=0.10240282540745069
95% CI=[0.09849778023270833, 0.1087406632298013]
outside_abs_delta_median=0.0016710829913438342
95% CI=[0.0011827974934236361, 0.0022994433961872982]
condition_response_ratio_median=58.80541587240437
95% CI=[39.903203784295094, 95.87650768499346]
fraction_ratio_gt_1=1.0
fraction_ratio_gt_2=1.0
```

结论：条件变化集中于 lesion mask 区域，112/112 病例的响应比均大于 2。这是当前项目最强的条件局部性阳性证据，但不能外推为病灶真实性、病灶分割准确性或临床有效性。

## 4. 论文建议表述

> 在 train-only 病例上，我们进一步进行了成对 counterfactual 审计。对每个病例和随机变体，保持解剖条件和采样协议不变，仅将 lesion-conditioned mask 替换为 lesion-null mask。112 对样本中，病灶区域绝对变化中位数为 0.1024（95% CI 0.0985--0.1087），非病灶支持区域变化中位数为 0.00167（95% CI 0.00118--0.00230），条件响应比中位数为 58.81（95% CI 39.90--95.88），所有病例响应比均大于 2。该结果支持病灶条件影响具有空间局部性；由于条件 mask 是生成输入而非模型预测分割，结果不等同于病灶真实性或下游分割性能证明。

> 在确定性 pooled 3D proxy 特征中，合成样本多样性约为真实 train-only 病例的 60.6%--61.2%，且来源质心覆盖约为真实多样性的 60.7%。该结果提示生成分布收缩，需在独立 3D 医学表征空间中进一步复核。

## 5. 当前停止边界

由于服务器上尚无新的独立 ADC/HIE external holdout：

- 不运行 external holdout lock/generation。
- 不运行 privacy train-vs-external audit。
- 不进行伪外部 reader study。
- 不把 BONBID validation/test 改名为 external。

下一项真正能提升顶刊证据等级的工作是获取新的 ADC/HIE 队列；在此之前，当前新增结果已足够作为论文补充实验和机制讨论，不建议继续堆模型实验。

