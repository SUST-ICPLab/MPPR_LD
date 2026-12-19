# Step19D 方法决策与服务器执行边界（2026-08-01）

## 结论先行

当前生产质量基线必须恢复并冻结为 Step16C Stage2：

```text
code/ultra/16c_multiscale_latent_diffusion/
  outputs/step16c_stage2_qres64_bc40_seed20260727/checkpoints/best.pt
```

Step16C 已完成双 seed validation、一次性 16 例 final-test 和三视图人工 PASS；它是本课题当前唯一已经证明“结构连续、细节可辨认、跨视图稳定”的生成主线。Step19C High64 不得替换它，也不得继续增加 epoch。

Step19C 的失败不是单纯 Mid32 漂移：`true-low32 + High64` 的 oracle 仍然被人工判定为噪声，状态为 `FAIL_HIGH64_STOCHASTIC_STAGE`。因此独立随机高频扩散层在当前数据规模和条件信息下没有学到可验证的解剖细节。

## 证据

| 分支 | 结果 | 解释 |
|---|---|---|
| Step16C Stage2, base_channels=40, time_dim=192 | 正式 PASS | 生产质量地板 |
| Step19C High64 full-chain | 视觉 FAIL | 高频能量增加但主要是噪声/伪纹理 |
| Step19C High64 oracle true-low32 | 仍视觉 FAIL | High64 随机阶段本身失败，不能归咎于 Mid32 |
| Step19C 数值 denoising loss | 约 0.282，不能阻止视觉失败 | MSE/扩散损失不是本任务的充分质量门禁 |

关键诊断文件：

```text
evaluation/step19c_high64_two_seed_full_val_gate/HIGH64_FULL_VISUAL_GATE.json
evaluation/step19c_high64_oracle_diagnostic/HIGH64_ORACLE_VISUAL_DIAGNOSIS.json
```

## 下一阶段唯一允许的模型路线

新建独立 `step19d_deterministic_paired_high_frequency_refiner`，不覆盖 Step19C 文件：

1. 先做 oracle upper-bound：输入 `true-low32`，目标为同病例 `true-high64 residual`；模型为确定性 3D U-Net/ResNet refiner，输出经过 `Q2 = I-U(D)` 投影。
2. 损失使用 paired Charbonnier/L1 为主，加入高频梯度损失、support/lesion 加权；不使用随机扩散采样噪声。
3. 先只在 validation oracle 做三视图人工门禁，并与 Step16C 的冻结 montage/指标对照。oracle 不超过 Step16C 质量，立即关闭 Step19D，生产仍用 Step16C。
4. 只有 oracle 通过后，才允许使用 Mid32 cross-fit OOF 的 generated-low32 做第二个训练条件；目标仍是同病例 paired high64，不把随机 generated-low32 与别的病例 high64 配成伪配对。
5. 任何新分支必须满足“视觉不劣于 Step16C”才可晋级；不得访问旧 test，不得按 test 调参，不得增加已失败 High64 的 epoch。

## 外部数据的正确用途

外部新生儿数据（例如 dHCP 类数据）只用于 autoencoder/latent 表征、anatomy/support encoder、segmentation prior、强度归一化和扫描仪域适配的预训练。外部数据不能直接作为未配对 high-frequency target，也不能改变 BONBID 的冻结 validation/test 合同。

## 联网检索状态

用户要求使用内置 Browser 检索当前方法；本轮浏览器在启动阶段连续被 Windows ACL 沙箱终止（`helper_unknown_error: apply deny-read ACLs`），因此本文件不把未联网核验的内容伪称为在线搜索结果。待 Browser 恢复后复核官方 MONAI 3D latent-diffusion、3D brain latent diffusion 和 anatomy/segmentation-conditioned synthesis，不改变上述本地证据驱动的路线决策。

## 当前进度

```text
Step14D/16C/16D/18/20     已关闭或冻结
Step19 external pretrain   双 seed PASS
Step19B                    已关闭，纹理弱于 Step16C
Step19C Mid32              OOF 完成并审计
Step19C High64             两 seed 数值稳定但 full/oracle 视觉 FAIL，正式冻结
Step19D                    已授权设计，尚未训练；第一步只做 deterministic oracle refiner
```
