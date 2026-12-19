# Step19C High64 双 seed 补充交接（2026-08-01）

本文件覆盖主交接及 seed1 补充交接中“等待 seed2”的旧状态。

- seed `20260737` 独立审计通过：`flags=[]`；最佳 epoch=194，best validation weighted projected v-MSE=`0.2845464989542961`，final epoch=214。
- seed2 `best.pt` SHA256：`4444AB5F5F68920E6A0644FC33F171AF4BA458F1E88DBD4F2787F713886546B7`。
- seed2 `final.pt` SHA256：`BF4BD8C819ECD366ACE68ADF1EF1287A7ED789C56ED8531EDB66F272575B33CB`。
- 双 seed 稳定性状态：`HIGH64_TWO_SEED_STABILITY_PASS_READY_FOR_FULL_DECODE_VALIDATION`；`flags=[]`。
- 两 seed 最佳 validation 指标相对差=`0.010418561794120073`，validation 曲线相关系数=`0.9999269575220078`，末 20 轮均值相对差=`0.006643404154669695`。
- 完整 validation 生成与解码现已获授权；仍不授权最终 MRI 清晰度结论。
- 下一入口：`run_high64_full_validation.sh`。它只使用 10 例 validation，运行两个 High64 seed 和两个冻结 Mid32 输入变体，随后生成数值审计及三视图 montage。
- Mid32 intermediate visual gate 的既有 `FAIL` 会被显式绑定；不得隐藏或改写该事实。
- 仍不得访问 Step19B 已使用的旧 16 例 test，也不得计算随机生成样本到真实个体的 paired reconstruction improvement。
