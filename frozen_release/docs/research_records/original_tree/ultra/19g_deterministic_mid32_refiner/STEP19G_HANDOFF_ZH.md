# Step19G 中文交接

状态：`READY_FOR_SERVER_FOLD0_SMOKE`。

Step19F train-only 增益校准选中1.0，与既有 Step19E validation逐像素等价，完整链继续 FAIL。瓶颈已明确转到
Mid32/低频解剖生成。Step19G 改用确定性配对16→32 refiner，并移除“随机OOF-low16对应真实mid residual”的
错误配对训练：真实low16接受paired latent+decoded MRI监督；OOF-low16仅接受同条件一致性监督。

冻结输入为56例train、Stage1 cross-fit OOF low16、Step19E oracle-PASS权重和Step19F closure。fold0完整合同是
45 fit/11 heldout；服务器smoke只截取4/2例、2 epoch、seed 20260760、base channels 24、FP32。

本地检查：
- Python语法 PASS；
- CLI导入 PASS；
- Bash语法与参数展开 PASS；
- 4/4核心测试 PASS；
- 真实Step19E权重严格加载 PASS；
- RTX 4070 8GB上一例真实自编码器decoded-loss两epoch前向/反向 PASS，无OOM/NaN；
- 本地一例 heldout score 0.696003→0.695798，仅为工程证据。
- CUDA avg_pool3d和trilinear-upsample反向不是跨GPU逐位确定，合同已明确登记。

Step19G未加载官方validation样本、未用其选择当前epoch，但上游warm-start已受validation选择；未来质量声明必须
使用新外部锁定holdout。当前禁止正式五折、官方validation、test和质量晋级。