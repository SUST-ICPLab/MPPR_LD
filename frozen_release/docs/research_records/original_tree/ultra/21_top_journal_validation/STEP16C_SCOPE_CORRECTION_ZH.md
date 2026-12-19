# Step16C 评估范围更正

最终被评估的生成模型是 **Step16C Stage2**。Step20 224 张合成图像由冻结的 Step16C Stage1/Stage2
checkpoint 生成，Step14D highres c2 s64 负责解码。

Step19B/Step14C AE 只作为冻结的医学 3D 特征提取器，用于 learned-feature sensitivity analysis，
不是生成模型，也不改变生产基线。

Step21 的旧形态目录使用了错误的 `>-0.95` 前景规则，已标记 INVALID。最终应运行：

```bash
bash code/ultra/21_top_journal_validation/run_bind_step16c_scope.sh
bash code/ultra/21_top_journal_validation/run_morphology_topology_step16c.sh
```

其中形态 v2 会复算 Step16C 冻结的 histogram-mode support 合同，并与
`code/ultra/16c_multiscale_latent_diffusion/dataset/case_contract_audit.csv` 的真实 train support fraction
逐病例校验，最大误差必须不超过 `1e-7`。
