# Figure legends / 图注

## Figure 1. Boundary repair improves internal fidelity and transfers to existing generated volumes.

(a) Paired reconstruction boundary mean absolute error for the frozen baseline (B0), matched original-loss control and accepted repair19, shown for the primary seed20260920. Each connected line represents one source case. (b) Generated average symmetric surface distance (ASD) relative to B0, measured by a separate automatic Gaussian/Otsu contour operator on the working grid. (c) Paired whole-image mean absolute error relative to B0. In b–c, every point is one source-level ratio; black horizontal marks indicate medians and dashed lines indicate no change. The same12 closed adaptation-audit cases are evaluated for each seed; seeds are repeated fits, not additional independent cases. Source-level generated metrics follow the frozen evaluator's averaging across existing variants. No significance tests are shown. All cases were included in historical foundation-model training; the audit tests the repair within this source-assisted setting, not external generalization or expert-validated anatomy.

中文：a展示12个闭合审核病例的逐例边界误差，连线表示同一病例；b展示生成图像自动轮廓ASD相对老模型的比值；c展示配对重建全局误差比值。两个种子分别展示，黑短线为中位数，虚线1表示不变。所有点均来自真实逐例记录，不将两个种子合并为24例。独立评价算子不等于人工解剖金标准。

## Figure 2. Global two-variant diversity is largely retained while editable-band diversity decreases.

(a) Source-level mean absolute differences between the two existing lesion-conditioned variants, expressed as repair/B0 ratios, over the whole image and the editable boundary band. Lines connect the same source. All12 audit sources are shown for the primary seed. These measurements characterize two frozen variants, not the full generative distribution. (b) Lesion-conditioned versus lesion-null response ratios within the protected lesion and outside it, shown separately for both training seeds on the same12 audit sources. Points at identical values may overlap; the underlying source table retains every observation. Dashed lines indicate unchanged response or diversity. The lesion response is preserved, while reduced editable-band diversity is an explicit cost of the repair. No inferential tests are shown.

中文：a用既有两个病灶条件变体间的平均绝对差衡量多样性，展示全图与可编辑边界带的不同变化；b展示病灶/空病灶响应在受保护病灶和病灶外的变化。均显示全部12例。局部多样性降低不能隐藏，也不能将两个变体的结果解释成完整生成分布已保真。

## Figure 3. Spatial localization of the accepted repair in a reproducibly selected audit case.

The example is the audit case nearest the median primary-seed paired boundary repair/B0 ratio, with ties resolved by pseudonym; the exact selection is recorded in the source-data JSON. The displayed slice has maximal conditioning-lesion area, with ties resolved by the first slice index. (a) Normalized source MRI. (b–c) Baseline and repaired paired reconstruction. (d–e) Baseline and repaired existing lesion-conditioned variant0. (f) Absolute generated change. Full128×128 fields are shown with identical grayscale[-1,1] in a–e and a fixed[0,0.15] sequential scale in f; no per-image contrast optimization, sharpening or local retouching is applied. Nearest-neighbor display preserves sampled pixels. Pixel distances are working-grid voxels, not calibrated millimeters. Generated images are source-conditioned samples, not paired-target reconstructions. The complete contact sheets include every source and existing branch/variant, preventing the selected example from substituting for whole-cohort review.

中文：代表病例按预先写明的中位效果规则选取，不选择视觉效果最好者；切片按病灶面积最大规则确定。展示源图、配对重建、新旧生成图及绝对变化图，保留完整视野与固定灰度。坐标为工作网格，不推断原始扫描方向或毫米尺寸。

## Contact sheets

Each page shows seven consecutive pseudonymized sources, all four existing lesion/null×variant0/1 samples, and their B0/repair19 counterparts. Center slice64 is displayed separately along each array axis, with identical grayscale[-1,1], full field of view and nearest-neighbor display. Axis labels are array axes, not anatomical orientation claims. Images are explicitly labeled B0 and R19. These sheets support visual checking of all224 existing generated volumes and do not constitute expert clinical approval.
