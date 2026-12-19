# Step19E decoded-edge guided refiner

Step19E 是 Step19D FAIL 后的新独立 redesign，不覆盖 Step19D 证据，也不是第二个 Step19D seed。

## 设计依据

- 2025 Res-SRDiff：residual error shifting，减少随机扩散步数并保留结构；
- 2026 HD-MCVN：image-domain + frequency/k-space + edge hybrid supervision；
- 2026 LRD-ESR-Net：coarse-to-fine residual decoupling 与 edge-prior guided SR；
- 2026 fetal MRI 方向：面向胎儿/新生儿脑部的 orientation-aware、结构保真优先，而非无约束纹理 hallucination。

## 本阶段改动

Step19E 从冻结 Step19D checkpoint warm-start，在相同 true-low32 -> true-high64 paired oracle 数据上，
通过冻结 transfer AE 解码为 128³ MRI 后加入：decoded MRI MAE、decoded gradient L1、decoded high-frequency L1、
decoded gradient-energy calibration；同时保留 Step19D latent Charbonnier/gradient/correlation/outside-support loss。

正式 seed 只允许 `20260740`，test 永远禁止。只有 smoke、formal train、validation sample、decoded audit 和视觉门禁
逐步通过，才允许继续；任何退化都保留 Step16C 生产地板。

## 本地 smoke

`step19e_edge_smoke_local_seed20260740` 已完成 GPU FP32 1-batch backward，有限值、checkpoint、decoded edge loss 和
Q2 约束均通过。该结果不是质量证据。
