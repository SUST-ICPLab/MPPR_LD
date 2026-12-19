

## 2026-08-02 Step19E 独立 decoded-edge redesign 已实现

Step19D 的 30 张 validation 三视图已证明 oracle 高频恢复方向可行，但 decoded gradient median 比 Step16C 低约 1.1%，
因此没有训练第二个 Step19D seed。已新建独立目录：
`code/ultra/19e_decoded_edge_guided_refiner/`。

方法选择经过公开论文检索后固定为确定性 paired refiner + 冻结 AE 解码监督，不重新引入随机 High64 diffusion：
`LRD-ESR-Net`（IEEE TMI 2026）强调 residual decoupling 和 edge-prior guided SR；
`HD-MCVN`（Phys Med Biol 2026）联合 image/frequency/edge 监督；
`Res-SRDiff`（Phys Med Biol 2025）使用 residual error shifting 降低扩散采样成本；
`IM-Diff`（IEEE JBHI 2025）和 2026 fetal MRI orientation-aware diffusion 说明结构/方向条件有价值，
但随机生成不适合作为本项目当前主线，因 Step19C 已在 oracle 条件下产生噪声。

Step19E 从冻结 Step19D checkpoint warm-start（不是第二 seed），在原 paired true-low32 -> true-high64 数据上，
通过冻结 transfer AE 解码到 128³ MRI，并加入 decoded MRI MAE、decoded gradient L1、decoded high-frequency L1
和 decoded gradient-energy calibration；同时保留 Step19D latent Charbonnier、latent gradient、correlation、
outside-support 约束。当前默认权重为 decoded MAE/gradient/high-frequency/energy = `0.5/2.0/1.0/4.0`，
这些权重来自真实 Step19D validation 单病例损失尺度诊断，而非 test 调参。

本地证据：

```text
py_compile PASS
Bash syntax PASS
pytest 2/2 PASS
GPU FP32 1-batch backward PASS
decoded gradient_l1=0.014255
decoded gradient energy prediction/target=0.027327 / 0.029915
finite=true；Q2 constraint preserved；test_used=false
run=step19e_edge_smoke_local_seed20260740
```

本地 smoke 不是质量证据。下一步只授权服务器运行 Step19E smoke；结果同步后必须先审计
training_summary、training_history、checkpoint 和显存/有限值状态，再决定是否授权唯一正式 seed `20260740`。


## 2026-08-02 服务器 smoke 审计 PASS

`step19e_edge_smoke_seed20260740` 已完成 2 epoch、4/2 train/validation 病例工程 smoke。
best checkpoint SHA256 为 `2946AF68457A5CF2B0AA8CDE89845565DF921C0DAB63BD6A76BCC6C449C6E26B`。
142/142 个 EMA 张量均相对 Step19D warm-start 发生更新，全部权重有限；decoded gradient energy
`0.02732736 -> 0.02732981`，decoded gradient L1 `0.01425320 -> 0.01425206`，方向正确。
`test_used=false`。该结果仅授权唯一正式 seed `20260740`，尚不构成质量 PASS。


## 2026-08-02 正式 seed20260740 训练审计 PASS

`step19e_edge_bc24_fp32_seed20260740` 完成 100/100 epoch，best epoch 100，checkpoint SHA256
`18401BDF3BF3619E45FE35F0623E9C5638D21CD596FAB8DA049DEAB82B22A1B0`。100 个 epoch 数值均有限，
142/142 个 EMA 张量真实更新。validation decoded gradient energy `0.0268205 -> 0.0283933`，
energy error `0.00374283 -> 0.00216994`，raw MAE `0.0914075 -> 0.0889673`，
cosine `0.842963 -> 0.853209`。不因 best epoch 位于预算末尾追加 epoch；下一步仅授权 10 例 validation sampling。
## 2026-08-02 validation sampling 与独立 numeric audit PASS

`step19e_edge_bc24_fp32_seed20260740_val` 已覆盖冻结的10/10个 validation 病例，payload SHA256 为
`74839026D91480711FBA02072041212F306764E5F90D385FD4EE9CF9EFC2FAA8`，Q2 最大误差 `2.5332e-7`，
`test_used=false`。独立 audit 的11项预注册检查全部通过，状态为
`NUMERIC_PASS_REQUIRES_STEP16C_NONDEGRADATION_VISUAL_REVIEW`，`flags=[]`。

Step19E/Step19D 的 latent MAE 为 `0.0889673/0.0914356`，decoded paired MRI MAE 为
`0.0210938/0.0212353`；Step19E gradient energy 为 `0.0281411`，比 Step19D `0.0268071` 更接近
real-AE `0.0302733`，且未低于 Step16C `0.0271087`。Step19E support MAE/Dice 为
`0.219042/0.656212`，均通过 Step16C 非退化门槛。


## 2026-08-02 30张三视图人工门禁 PASS（仅限 oracle High64）

10个 validation 病例的 axial/coronal/sagittal 共30张面板已全部审阅。所有病例中 Step19E 均未出现
随机噪声、结构断裂、边界振铃或 support 泄漏；相对 Step19D 呈一致但较小的清晰度改善，并保持
true-low32 提供的解剖。正式门禁：

```text
evaluation/step19e_edge_bc24_fp32_seed20260740_val_gate/EDGE_VISUAL_GATE.json
status=PASS
SHA256=95EBCFB00759425327F301F9929081E541A05EA24C41E76B72EAC1A52F69982B
```

这不是完整生成链 PASS，因为当前条件仍是 true-low32 oracle。门禁明确保持
`full_chain_quality_claim_authorized=false`、`second_seed_authorized=false`、
`additional_training_epochs_authorized=false`、`test_access_authorized=false`。
下一步只允许用冻结 Step19E 对 generated-low32 validation 做无训练端到端诊断；若结果仍差，后续必须
重构低频/Mid32 解剖生成，而不是继续调 High64。
## 2026-08-02 generated-low32 full-chain 正式 FAIL

20个冻结 generated-low32 validation 样本均由 Step19E 确定性处理，没有新增随机性。20/20 样本
gradient distance 均改善；gradient energy 0.0222214 -> 0.0290008，接近 real-AE 0.0302733
并优于 Step16C 0.0271087。Q2、low32 preservation、support MAE、Step16C support 地板和
replicate diversity 均通过。

唯一失败项是 marginal support Dice 0.670662 -> 0.659540，下降 0.011122，略超预注册
0.01 容差。14/20个配对变化虽为正，且配对变化中位数 +0.010759，但不能事后修改聚合规则。
30张三视图诊断显示总体清晰度明显改善且无随机噪声，但病例178、290有真实边界收缩。

正式文件：
evaluation/step19e_edge_generated_low32_seed20260740_val_gate/GENERATED_FULL_CHAIN_GATE.json
status=FAIL
SHA256=775A943FE14FAE7487FD401A33D040F758D7BFE5195201ECC1AA524D1957A2B2

Step16C 继续作为生产地板。下一步只授权 Step19F 使用56例 train-only OOF 在
0.70/0.80/0.90/1.00 中做全局 High64 增益校准；不修改模型权重，不读取 validation/test，
不训练第二 seed，不增加 epoch。
