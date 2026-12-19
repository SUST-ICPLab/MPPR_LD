# Step19G fold0 smoke 审计续接（2026-08-02）

## 当前结论

服务器输出 `outputs/step19g_mid32_deterministic_fold0_smoke/` 已完成只读工程审计。

- checkpoint SHA256：`1CD7FB580045286037C8D12B282865097AD34D531DF038E01C1690D2D59664EF`，与 summary 一致。
- stage、fold0、epoch2、`test_used=false` 正确。
- EMA 的 142/142 个浮点张量相对 Step19E warm-start 均真实更新，全部有限，状态布局完全兼容。
- heldout total：`0.724627 -> 0.722176`。
- decoded MAE：`0.033985 -> 0.033870`。
- decoded gradient L1：`0.015143 -> 0.015107`。
- decoded high-frequency L1：`0.010759 -> 0.010732`。
- OOF consistency：`0.052724 -> 0.052424`。

这些变化方向一致但幅度很小，只能判定训练链路有效，不能证明图像质量提升，也不授权正式五折。

## 下一步

已新增 `scripts/audit_heldout_smoke_v2.py` 和 `run_19g_heldout_audit_smoke_v2.sh`。该诊断只处理同一 fold 的 2 个
train-only heldout 病例，输出 6 张三视图面板，比较：

1. real-AE；
2. true-low16-only；
3. warm-start true-low16；
4. Step19G true-low16；
5. OOF-low16-only；
6. Step19G OOF-low16。

它不加载官方 validation/test；OOF 分支不计算伪 paired MRI 误差。服务器唯一下一条命令：

```bash
cd "<PROJECT_ROOT>"
conda activate infants
RUN_DIR=code/ultra/19g_deterministic_mid32_refiner/outputs/step19g_mid32_deterministic_fold0_smoke \
OUTPUT_DIR=code/ultra/19g_deterministic_mid32_refiner/evaluation/step19g_fold0_heldout_smoke_audit \
DEVICE=cuda \
bash code/ultra/19g_deterministic_mid32_refiner/run_19g_heldout_audit_smoke_v2.sh
```

完成后同步：

```text
code/ultra/19g_deterministic_mid32_refiner/evaluation/step19g_fold0_heldout_smoke_audit/
```

在数值摘要和 6 张面板人工复核完成前，不授权正式五折、第二 seed、官方 validation、test 或质量声明。
