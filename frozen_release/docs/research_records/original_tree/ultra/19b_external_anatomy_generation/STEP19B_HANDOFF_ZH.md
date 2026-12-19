# Step19B 交接：2026-07-29

## 已完成

- Step19A 两种子 promotion 已验证为 `PROMOTED`，`test_used=false`。
- 固定选择 seed20260729 transfer checkpoint，选择依据是两个 promoted seed 中 validation lesion-L1 最低。
- 实现 Step19 -> `HighResAutoencoder` 权重转换及逐元素等价审计。
- 实现物理上仅含 56 train + 10 validation 的 deterministic mu 导出。
- 建立独立 Step19B 多尺度数据、Stage1、五折 OOF、Stage2 训练/采样/审计/人工门/promotion 代码。
- 删除未适配的旧 Step16C final-test 入口，防止在 validation promotion 前误读测试集。
- 本地真实运行通过：转换误差 0、66 例 CUDA 导出、dataset build/audit、support/scale 视觉复核和 Stage1 CUDA smoke。

## 尚未完成

- 服务器尚未生成正式 Step19B integration contract 和 latent。
- 服务器 dataset/support/scale gates 尚未完成。
- Stage1 两正式 seed、五折 OOF、Stage2 两正式 seed 均尚未运行。
- 尚无 Step19B 生成质量结论，也尚未授权 test。

## 当前完成度

```text
Step19A evidence                    100%
Step19B code through val promotion 100%
Step19B local runtime verification 100%
Step19B formal server evidence      ~0%
Step19 external-pretraining branch ~60%
```

这里的 60% 包含已经闭合的 Phase A 和已完成的 Phase B 工程，不表示最终生成效果已证明。生成效果必须由服务器正式 Stage1/Stage2 双种子 validation gate 决定。

## 下一条且唯一授权的服务器命令

```bash
cd ~/Projects/Generation\ Learning
conda activate infants

bash code/ultra/19b_external_anatomy_generation/run_prepare_integration.sh
```

完成后同步整个目录：

```text
code/ultra/19b_external_anatomy_generation/integration/
```

必须先复核 `STEP19B_INTEGRATION_CONTRACT.json`、转换 checkpoint SHA256 和三项等价误差，再授权潜变量导出。不要同时运行下一条命令。

完整后续命令图见 `README_ZH.md`。
