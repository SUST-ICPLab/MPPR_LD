# STEP14C 主交接续页：Step19G fold0 smoke（2026-08-02）

`step19g_mid32_deterministic_fold0_smoke` 已完成 2 epoch、4 fit/2 heldout 的服务器 smoke。checkpoint SHA256
为 `1CD7FB580045286037C8D12B282865097AD34D531DF038E01C1690D2D59664EF`，与 summary 一致；142/142 个 EMA
浮点张量相对 Step19E warm-start 真实更新，全部有限，epoch2/fold0/test 隔离合同正确。

heldout total `0.724627 -> 0.722176`，decoded MAE `0.033985 -> 0.033870`，decoded gradient L1
`0.015143 -> 0.015107`，decoded high-frequency L1 `0.010759 -> 0.010732`，OOF consistency
`0.052724 -> 0.052424`。变化方向一致但幅度很小，因此仅记为工程 smoke PASS，不得写成质量晋级。

已实现只读 heldout 诊断入口 `code/ultra/19g_deterministic_mid32_refiner/run_19g_heldout_audit_smoke_v2.sh`。
下一步只对 2 个 train-only heldout 病例生成 warm-start/Step19G/real-AE 对照和 6 张三视图面板；不加载官方
validation/test，OOF 分支不计算伪 paired MRI 误差。完成数值与人工视觉审计前，正式五折、第二 seed、官方
validation 和质量声明均未授权。详细命令见
`code/ultra/19g_deterministic_mid32_refiner/STEP19G_SMOKE_AUDIT_ADDENDUM_ZH.md`。
