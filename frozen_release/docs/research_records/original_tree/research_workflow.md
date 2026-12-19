# 面向新生儿脑损伤的解剖-病灶条件可控生成学习算法研究

## 1. 课题定位

本课题研究一种面向新生儿脑损伤 MRI 的可控生成学习算法。核心目标不是设计一个分割算法，也不是单纯做数据增强，而是构建一个能够根据解剖结构和病灶条件生成医学上合理的新生儿脑 MRI 的生成模型。

更准确地说，本课题希望解决的问题是：

```text
新生儿脑损伤 MRI 数据稀缺、专家病灶标注成本高、病灶样本分布不均衡。
能否通过生成学习方法合成真实、多样、可控的新生儿脑损伤 MRI 数据，
并证明这些数据对下游医学影像分析任务有实际价值？
```

推荐课题名称：

```text
面向新生儿脑损伤的解剖-病灶条件可控生成学习算法研究
```

不建议在完全依赖公开数据集的情况下把题目限定为“早产儿 PWML”，原因是公开数据中严格针对早产儿 PWML 且带专家病灶标注的 MRI 数据较少。更稳妥的主线是以新生儿 HIE / 脑损伤数据作为主要实验对象，将早产儿白质损伤作为背景意义或未来扩展方向。

## 2. 核心研究目标

本课题最终希望实现一个可控医学影像生成系统，能够生成：

```text
Synthetic Healthy / Pseudo-Healthy Neonatal MRI
Synthetic Injured Neonatal MRI
Synthetic Lesion Mask
Synthetic Tissue / Anatomy Label
Counterfactual Lesion Difference Map
Clinical / Lesion Metadata
```

其中，分割模型、分类模型或严重程度预测模型只作为后续验证工具，用来证明生成数据是否真实、有用、可控，以及能否提升下游任务表现。

本课题的核心贡献可以概括为：

```text
1. 构建新生儿脑损伤病灶先验。
2. 设计解剖-病灶条件控制的 3D 生成模型。
3. 引入 lesion-aware attention 增强小病灶和局部病理生成能力。
4. 实现健康/损伤反事实配对生成。
5. 从真实性、多样性、可控性和下游可用性评价生成数据价值。
```

## 3. 数据集选择与角色划分

### 3.1 主数据集：BONBID-HIE

数据链接：

- [BONBID-HIE Challenge](https://bonbid-hie2023.grand-challenge.org/data/)
- [BONBID-HIE Zenodo](https://zenodo.org/records/10602767)

本课题建议将 BONBID-HIE 作为主实验数据集。

用途：

```text
1. 作为新生儿脑损伤主数据集。
2. 学习 HIE 脑损伤病灶的形态、强度和空间分布。
3. 利用专家 lesion mask 构建病灶先验。
4. 训练 lesion-conditioned generation 模型。
5. 作为下游病灶分割或严重程度预测验证数据。
```

注意：

BONBID-HIE 不是严格意义上的早产儿 PWML 数据集，而是新生儿缺氧缺血性脑病数据集。因此论文或开题报告中应避免将其直接描述为“早产儿脑白质损伤数据集”。更专业的表述是：

```text
本研究以公开新生儿 HIE 脑损伤 MRI 数据为主要实验对象，
探索解剖-病灶条件可控生成方法，
为新生儿脑损伤数据扩增和下游分析提供支持。
```

### 3.2 辅助数据集：dHCP Neonatal Data

数据链接：

- [dHCP Neonatal Data Release](https://www.developingconnectome.org/)

dHCP 可作为健康或相对正常的新生儿脑结构先验来源。

用途：

```text
1. 学习正常新生儿脑形态和组织结构。
2. 预训练 VAE 或解剖表征模块。
3. 辅助构建 anatomy-conditioned generation。
4. 提供健康脑结构分布参考。
```

注意：

dHCP 的模态、扫描协议和数据分布与 BONBID-HIE 不完全一致，不能简单与 BONBID-HIE 直接混合作为同一目标分布训练。更稳妥的使用方式是：

```text
dHCP 用于解剖先验学习或预训练；
BONBID-HIE 用于病灶生成主实验；
跨数据集使用时需要做模态选择、空间标准化和域差异分析。
```

### 3.3 可选辅助数据集：FeTA

数据链接：

- [FeTA: Fetal Tissue Annotation Dataset](https://www.nature.com/articles/s41597-021-00946-3)

FeTA 是胎儿脑 MRI 数据，不是新生儿脑损伤数据。它适合作为组织标签和解剖先验参考，不建议作为主生成目标。

用途：

```text
1. 学习胎儿/围产期脑组织结构。
2. 辅助 label-to-image 生成实验。
3. 作为组织分割标签的参考数据。
4. 用于探索 anatomy condition 的预训练。
```

注意：

FeTA 与新生儿 HIE 脑损伤之间存在年龄、模态和病理差异，因此只能作为辅助资源，不能作为证明新生儿脑损伤生成有效性的主要依据。

## 4. 研究主线

本课题的逻辑主线建议组织为：

```text
1. 新生儿脑损伤病例稀缺，专家标注困难。
2. 传统数据增强无法生成真实、多样、可控的病理样本。
3. 公开 HIE 数据提供了真实病灶标注，可用于病灶先验建模。
4. 健康新生儿数据可用于学习正常脑解剖结构。
5. 提出解剖-病灶条件可控生成模型。
6. 模型根据 tissue map、lesion mask 和 lesion metadata 生成 MRI。
7. 通过 lesion-aware attention 强化病灶区域生成质量。
8. 通过反事实配对生成展示病灶效应。
9. 通过图像质量、医学分布、病灶可控性和下游任务验证方法有效性。
```

## 5. 数据预处理流程

所有数据尽量统一为 NIfTI 格式：

```text
.nii.gz
```

建议目录结构：

```text
data/
  BONBID_HIE/
    images/
    lesion_masks/
    metadata.csv
  dHCP/
    images/
    tissue_masks/
    metadata.csv
  FeTA/
    images/
    tissue_masks/
    metadata.csv
```

推荐预处理步骤：

```text
1. 检查数据完整性。
2. 排除严重运动伪影或空间异常样本。
3. 统一图像方向，例如 RAS。
4. 重采样到统一体素大小。
5. 进行 skull stripping，若原数据未提供脑掩膜。
6. N4 bias field correction。
7. 强度归一化。
8. 裁剪或 padding 到统一尺寸。
9. 保存 image、lesion mask、tissue mask 和 metadata。
```

强度归一化建议：

```text
percentile clipping: 0.5% - 99.5%
min-max normalization to [0, 1]
```

图像尺寸建议：

```text
Whole volume: 128 x 128 x 128
Patch-based: 64 x 64 x 64
```

如果显存有限，优先采用 patch-based 或 2.5D 训练策略。

## 6. 病灶先验建模

病灶先验是本课题的关键部分。生成模型不能只是随机生成脑 MRI，而应该学习真实脑损伤病灶的空间和形态规律。

建议从 BONBID-HIE 的 lesion mask 中统计：

```text
1. lesion volume distribution
2. lesion number distribution
3. lesion location heatmap
4. left / right hemisphere distribution
5. lesion-to-ventricle distance
6. lesion-to-white-matter relationship
7. focal / multifocal / diffuse pattern
8. mild / moderate / severe injury grouping
9. MRI / ADC intensity distribution inside lesion region
```

构建病灶先验库：

```text
Lesion Prior Bank
  small lesion
  medium lesion
  large lesion
  single lesion
  multi-focal lesion
  bilateral lesion
  periventricular lesion
  diffuse lesion
  mild injury
  moderate injury
  severe injury
```

该先验库后续用于控制生成模型，使其生成医学上更合理的脑损伤样本。

## 7. 基线方法

在提出主算法之前，需要建立清晰的 baseline。

### 7.1 传统数据增强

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

作用：

```text
验证普通增强是否足以解决脑损伤样本不足问题。
```

### 7.2 病灶 Copy-Paste

流程：

```text
1. 从真实脑损伤样本中提取 lesion patch。
2. 根据病灶先验选择合理植入位置。
3. 将 lesion patch 植入健康或 pseudo-healthy MRI。
4. 做边缘平滑、强度匹配和形态扰动。
5. 同步生成 lesion mask。
```

优点：

```text
简单、可解释、容易实现，适合作为强 baseline。
```

缺点：

```text
病灶与周围组织融合可能不自然，难以学习复杂病理变化。
```

### 7.3 Label-to-Image Synthesis

输入：

```text
tissue label + lesion label
```

输出：

```text
synthetic MRI
```

作用：

```text
验证解剖标签和病灶标签能否作为有效生成条件。
```

### 7.4 Unconditional 3D Diffusion

输入：

```text
noise
```

输出：

```text
synthetic MRI
```

作用：

```text
证明无条件生成模型难以稳定生成可控病灶，
从而体现解剖条件和病灶条件的必要性。
```

## 8. 主算法设计

推荐主算法：

```text
Anatomy- and Lesion-Conditioned 3D Latent Diffusion Model
```

中文名称：

```text
解剖-病灶条件约束的 3D 潜空间扩散生成模型
```

整体框架：

```text
Real MRI
  -> 3D VAE Encoder
  -> Latent Representation
  -> Conditional Diffusion Model
  <- Tissue Map + Lesion Mask + Lesion Metadata
  -> 3D VAE Decoder
  -> Synthetic MRI
```

条件输入分为三类：

```text
Anatomy Condition:
  brain mask
  white matter mask
  gray matter mask
  ventricle mask
  CSF mask
  tissue segmentation map

Lesion Condition:
  lesion mask
  lesion size
  lesion number
  lesion location
  lesion severity
  lesion pattern

Clinical / Metadata Condition:
  gestational age
  postmenstrual age
  sex
  brain volume
  ventricle volume
  injury severity score
```

如果公开数据中的 metadata 不完整，第一阶段建议只使用：

```text
tissue map + lesion mask + lesion severity label
```

## 9. 注意力机制设计

注意力机制在本课题中不是用于分割，而是用于增强生成控制能力。

### 9.1 Cross-Attention Conditioning

将组织标签、病灶 mask 和 metadata 注入扩散 U-Net，使模型知道不同解剖区域和病灶区域的位置。

### 9.2 Lesion-Aware Attention

在扩散模型中增强病灶区域特征，使模型重点生成病灶区域的局部纹理、边界和强度变化。

作用：

```text
减少小病灶被生成得模糊、消失或位置漂移的问题。
```

### 9.3 Anatomy-Aware Attention

利用 tissue map 引导模型关注脑室、白质、灰质和脑脊液等不同组织结构，保证生成结果具有合理的新生儿脑解剖形态。

### 9.4 Multi-Scale Attention

在多尺度 latent feature 中同时建模：

```text
global brain shape
local tissue boundary
small lesion detail
```

可将创新模块命名为：

```text
Lesion-Aware Cross Attention, LACA
```

## 10. 反事实配对生成

反事实配对生成是本课题的重要亮点，但表述需要谨慎。由于真实数据中通常不存在同一新生儿的健康/损伤配对 MRI，因此生成的差异图不应被直接称为真实因果证据，而应表述为：

```text
counterfactual lesion difference map
或
synthetic lesion effect map
```

目标是对同一个 latent subject 生成两个版本：

```text
Healthy / Pseudo-Healthy Version
Injured Version
```

二者共享：

```text
brain anatomy
age condition
scan style
global intensity distribution
```

只改变：

```text
lesion condition
```

最终得到：

```text
synthetic_healthy.nii.gz
synthetic_injured.nii.gz
synthetic_lesion_mask.nii.gz
counterfactual_lesion_difference_map.nii.gz
```

该结果可用于展示病灶控制效果和模型可解释性。

## 11. 训练流程

### 11.1 第一阶段：训练 3D VAE

目标：

```text
学习 MRI 到 latent space 的压缩和重建。
```

损失函数：

```text
Lvae = L1 reconstruction loss + KL loss + perceptual / feature loss
```

如果数据量有限，可先用 dHCP 或 FeTA 学习解剖结构，再用 BONBID-HIE 微调。

### 11.2 第二阶段：训练无条件生成 baseline

目标：

```text
验证普通 3D latent diffusion 是否能生成基本合理的新生儿脑 MRI。
```

该阶段作为 baseline，不作为最终方法。

### 11.3 第三阶段：训练解剖条件生成模型

输入：

```text
latent noise + tissue map / brain mask
```

目标：

```text
验证 anatomy condition 是否能提升脑结构合理性。
```

### 11.4 第四阶段：训练病灶条件生成模型

输入：

```text
latent noise + lesion mask + lesion metadata
```

目标：

```text
验证 lesion condition 是否能控制病灶位置、大小和严重程度。
```

### 11.5 第五阶段：完整模型训练

完整模型包括：

```text
3D latent diffusion
+ anatomy condition
+ lesion condition
+ lesion-aware cross attention
+ counterfactual pair generation
```

总损失函数可设计为：

```text
L = Ldiffusion
  + lambda1 Lanatomy
  + lambda2 Llesion
  + lambda3 Lcontrast
  + lambda4 Lcounterfactual
```

其中：

```text
Lanatomy: 保证生成图像符合组织结构。
Llesion: 强化病灶区域真实性。
Lcontrast: 保证健康/损伤差异集中在病灶区域。
Lcounterfactual: 保证非病灶区域在配对生成中保持一致。
```

## 12. 评价指标

本课题的评价重点是生成数据质量、医学合理性、病灶可控性和下游可用性，而不是单一分割 Dice。

### 12.1 图像真实性

可使用：

```text
FID / KID based on medical 3D feature extractor
MS-SSIM
radiomics feature distance
expert visual assessment
```

注意：

普通自然图像上的 FID、LPIPS 不一定适合 3D 医学 MRI，应优先使用医学特征提取器或任务相关特征。

### 12.2 医学分布一致性

比较真实数据和生成数据的：

```text
brain volume distribution
ventricle volume distribution
lesion volume distribution
lesion number distribution
lesion location heatmap
lesion intensity distribution
tissue proportion distribution
```

### 12.3 多样性

```text
MS-SSIM between generated samples
latent interpolation visualization
lesion size coverage
lesion location coverage
lesion severity coverage
```

### 12.4 病灶可控性

评价输入 lesion condition 与生成结果是否一致：

```text
overlap between input lesion mask and generated lesion effect
lesion-region intensity difference
non-lesion consistency
severity-condition correlation
lesion location error
```

### 12.5 下游可用性

训练组：

```text
Real only
Synthetic only
Real + Synthetic
```

测试组：

```text
Real held-out test set
```

下游任务：

```text
lesion segmentation
brain injury classification
injury severity prediction
```

评价重点：

```text
Real + Synthetic 是否优于 Real only。
Synthetic only 是否具有基本可迁移性。
生成数据是否提升小病灶或少数类别表现。
```

## 13. 实验分组

建议实验设计如下：

| 实验组 | 方法 | 目的 |
|---|---|---|
| Exp 1 | 传统数据增强 | 最基础增强 baseline |
| Exp 2 | Copy-paste lesion synthesis | 简单病灶合成 baseline |
| Exp 3 | Unconditional 3D diffusion | 无条件生成 baseline |
| Exp 4 | Anatomy-conditioned diffusion | 验证解剖条件作用 |
| Exp 5 | Lesion-conditioned diffusion | 验证病灶条件作用 |
| Exp 6 | Anatomy + lesion-conditioned diffusion | 验证解剖和病灶联合控制 |
| Exp 7 | Ours full model | 解剖 + 病灶 + 注意力 + 反事实配对 |

需要证明：

```text
1. Ours 生成图像更真实。
2. Ours 生成病灶更符合医学分布。
3. Ours 生成结果可控性更强。
4. Ours 生成数据能够提升下游任务表现。
```

## 14. 可视化展示

论文或汇报中建议展示：

```text
1. Real Healthy / Pseudo-Healthy MRI
2. Synthetic Healthy / Pseudo-Healthy MRI
3. Real Injured MRI
4. Synthetic Injured MRI
5. Input Lesion Mask
6. Generated Lesion Effect
7. Counterfactual Pair
8. Counterfactual Lesion Difference Map
9. Lesion Location Heatmap
10. Real vs Synthetic Statistical Distribution
```

推荐图像排列：

```text
Column 1: Real / Pseudo-Healthy
Column 2: Synthetic Healthy
Column 3: Real Injured
Column 4: Synthetic Injured
Column 5: Lesion Mask
Column 6: Counterfactual Difference Map
```

## 15. 关键风险与控制策略

### 15.1 数据域差异风险

风险：

```text
BONBID-HIE、dHCP、FeTA 的年龄、模态、扫描协议和病理状态不同。
```

控制策略：

```text
以 BONBID-HIE 作为主实验数据；
dHCP / FeTA 只作为解剖先验或预训练辅助；
不要把跨数据集结果直接解释为同一分布。
```

### 15.2 题目范围过大风险

风险：

```text
如果同时强调早产儿 PWML、HIE、胎儿 MRI、健康新生儿和反事实因果解释，
课题会显得过大且难以验证。
```

控制策略：

```text
主线锁定为新生儿 HIE / 脑损伤可控生成；
早产儿 PWML 作为背景意义或未来拓展。
```

### 15.3 评价指标不充分风险

风险：

```text
仅用 FID、SSIM 或 PSNR 不能充分证明医学影像生成质量。
```

控制策略：

```text
加入病灶体积分布、位置热图、下游任务、专家评估和可控性指标。
```

### 15.4 算力不足风险

风险：

```text
完整 3D latent diffusion 对显存和数据量要求较高。
```

控制策略：

```text
先实现 2.5D 或 64x64x64 patch-based MVP；
先完成 copy-paste 和 label-to-image baseline；
再逐步升级到完整 3D latent diffusion。
```

### 15.5 数据许可与伦理风险

风险：

```text
公开数据集可能存在访问协议、署名、非商业或禁止衍生发布限制。
```

控制策略：

```text
下载和使用前确认数据许可；
论文中规范引用数据来源；
公开模型或合成数据前确认是否允许发布衍生数据。
```

## 16. 推荐实施顺序

建议按照以下顺序推进：

```text
1. 下载并整理 BONBID-HIE 数据。
2. 完成 BONBID-HIE 图像和 lesion mask 预处理。
3. 统计 lesion volume、location、number 和 intensity distribution。
4. 建立 Lesion Prior Bank。
5. 实现传统增强 baseline。
6. 实现 copy-paste lesion synthesis baseline。
7. 训练或复用 3D VAE。
8. 训练 unconditional latent diffusion baseline。
9. 加入 anatomy condition。
10. 加入 lesion condition。
11. 加入 lesion-aware cross attention。
12. 实现 counterfactual pair generation。
13. 完成真实性、分布一致性和可控性评估。
14. 用生成数据增强下游分割或分类任务。
15. 整理可视化结果。
16. 撰写开题报告、论文或阶段性成果。
```

## 17. 最低可行版本

为了保证课题能够成功进行，建议先完成最低可行版本：

```text
1. 使用 BONBID-HIE 作为唯一主数据集。
2. 完成 lesion mask 统计和病灶先验建模。
3. 实现 copy-paste baseline。
4. 实现 lesion-conditioned diffusion 或 2.5D diffusion。
5. 生成 synthetic injured MRI + lesion mask。
6. 用 Real only、Synthetic only、Real + Synthetic 验证下游任务。
```

只要最低可行版本完成，本课题就已经具备完整闭环：

```text
数据 -> 病灶先验 -> 可控生成 -> 合成数据 -> 下游验证 -> 论文结果
```

## 18. 最终交付物

课题最终应形成：

```text
1. 一个解剖-病灶条件可控生成算法。
2. 一个新生儿脑损伤合成 MRI 数据集。
3. 对应 synthetic lesion mask。
4. 对应 tissue / anatomy condition。
5. healthy / pseudo-healthy 与 injured 反事实配对样本。
6. counterfactual lesion difference map。
7. 病灶先验统计结果。
8. 图像生成质量评估结果。
9. 医学分布一致性评估结果。
10. 下游任务验证结果。
11. 可视化展示图。
12. 开题报告、论文或项目报告。
```

## 19. 核心总结

本课题应被设计为一个可控医学影像生成系统：

```text
用公开新生儿脑损伤数据学习真实病灶规律；
用健康或相对正常的新生儿数据学习正常脑解剖结构；
通过解剖条件、病灶条件和注意力机制生成新生儿脑损伤 MRI；
通过反事实配对生成展示病灶影响区域；
最后用医学分布一致性和下游任务验证生成数据是否具有实际价值。
```

最核心的算法路线是：

```text
3D Latent Diffusion
+ Anatomy Condition
+ Lesion Condition
+ Lesion-Aware Cross Attention
+ Counterfactual Pair Generation
```

最稳妥的课题表述是：

```text
面向新生儿脑损伤的解剖-病灶条件可控生成学习算法研究
```

