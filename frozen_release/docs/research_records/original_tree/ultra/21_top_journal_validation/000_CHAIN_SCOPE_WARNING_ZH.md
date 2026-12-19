# 强制链路边界说明

`generate_external_holdout.py` 复用的是：

```text
Step19B promoted Stage1 + Step19B promoted Stage2 + Step19B frozen Autoencoder
```

它不是原始 `Step16C Stage2` sampler。两条链的 latent contract、checkpoint 和条件协议不能混用。

因此：

- 运行该脚本得到的结果只能标记为 `step19b_external_chain_external_holdout`。
- 不能把该结果写成 Step16C 的外部泛化结果。
- 若论文主张评估生产基线 Step16C，必须使用 Step16C 自己的采样脚本、checkpoint、latent payload 和参数协议，并另建输出目录。
- 不要把 Step19B 生成的 `external_generated_manifest.csv` 接入 Step16C 的下游效用实验。
- 当前脚本输出的 annotation 是 conditioning mask，不是模型预测 segmentation，也不能直接当作可信生成标签。

推荐先运行 Step19B 外部审计，确认流程与条件控制；Step16C 外部审计应作为另一个独立实现任务，不应在服务器上通过替换 checkpoint 路径强行运行。
