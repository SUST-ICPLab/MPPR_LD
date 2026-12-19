# Step19F 中文交接

Step19E generated-low32 full-chain validation 的清晰度显著改善，20/20 样本梯度距离都更接近 real-AE，
但 marginal support Dice `0.670662 -> 0.659540`，下降 `0.011122`，略超预注册 `0.01` 容差，
因此正式 gate 为 FAIL，不能晋级。

Step19F 仅用56例 train-only cross-fit OOF 做确定性全局增益校准。候选固定为
`0.70/0.80/0.90/1.00`；候选必须同时满足 support MAE/Dice、gradient improvement、不过度锐化门槛，
再选择 decoded gradient 最接近 real-AE 的系数。validation 和 test 不参与选择。

## 2026-08-02 发布前终检

修改后的 train-only 实现已通过 `py_compile`、`bash -n` 和本机 `nnunet` 环境 CLI 导入检查。
CLI 已移除旧的 `--baseline-samples` 参数；输入验证入口为 `verify_train_only_inputs`，56例数据选择不读取
official validation 或 test。旧脚本备份已移出服务器同步目录。

当前尚未生成 `calibration/step19f_oof_gain_calibration_v1/`，因此 Step19F 状态仍是
`READY_TO_RUN_TRAIN_ONLY_CALIBRATION`，不是校准 PASS。服务器只允许运行 README 中登记的单条校准命令；
完成后先同步整个 calibration run 目录并本地审计，不得直接运行 frozen validation。

## 2026-08-02 正式校准与冻结 validation 闭合

`step19f_oof_gain_calibration_v1` 完整包含7个文件。四个冻结候选 0.70/0.80/0.90/1.00 均通过
train-only 门槛；按预注册规则选中 `gain=1.0`。56/56 OOF 病例的梯度距离改善，median gradient energy
由 0.022769 提高到 0.028984，接近 real-AE 0.029666；support MAE/Dice 配对变化中位数为
-0.015251/+0.008742。12个代表病例的三视图面板未见新增随机噪声、振铃或结构断裂。

逐病例仍存在异质性：gain=1.0 下19/56病例 support Dice 下降，8例下降超过0.005；病例350最差，
Dice 变化 -0.026201、MAE 变化 +0.041785。该风险不改变已冻结的中位数选择规则，但必须保留为局限性。

关键闭合：选中的 gain 恰好是1.0，而既有 Step19E frozen validation 已按
`generated_parent + predicted_high_residual64` 计算。因此再次运行会逐像素复现旧结果，没有信息增益。
只读闭合凭证状态为 `FROZEN_VALIDATION_FAIL_SELECTED_GAIN_EQUIVALENT_TO_STEP19E`，SHA256
`DDFCF01C9827DCE226CE1A2EFD41C897752A6B3F0047022E44F93F48A3063DA7`。既有 validation support Dice
0.670662 -> 0.659540，下降0.011122，仍超过0.01冻结容差；Step16C 继续作为生产地板。

禁止重复运行 frozen validation、第二 seed、追加 epoch、访问 test 或事后改阈值。下一阶段必须直接处理
Mid32/低频解剖生成漂移，而不是继续调 High64 增益。