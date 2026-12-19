# 最终状态入口（2026-09-20 整理版）

**最新结论（第十九轮已通过本次全部工程验收，并完成真实推理接入）**：两个训练种子均通过12tune、12例封闭适配audit的原始/扩展/补充检查与独立记录复算。审计集背景误差下降43.94%/43.96%，生成自动ASD下降7.45%/7.45%；逐例全图多样性最低保留95.79%/95.92%。病灶保护、条件局部性、最差值/固定失败计数、原latent Q/低频均通过。4fit×5输入真实推理与原评估逐值一致，正式加载入口1fit×5输入也完全一致。固定使用审计前指定的seed20260920修复层，原Step16C/AE权重不覆盖。边界带多样性下降仍需披露；本结论限于原定工程范围，自动边界不是专家标注，历史预训练病例不是外部泛化人群。

**后续探索性诊断更新**：[服务器 Step22 诊断](server_debug_20260920/SERVER_DEBUG_REPORT_ZH.md)发现原 support 比较受真实/生成强度尺度与零填充处理影响。冻结模型和旧结果保留，但以下“全局形态偏差”的解剖解释应同时阅读该敏感性分析；新模型修复尚未完成。

**2026-09-22 修复实验更新**：[第二种子独立复算](server_debug_20260920/REPAIR17_SECOND_SEED_INDEPENDENT_RECORD_AUDIT.json)确认边界/对照和逐病例全图多样性两项失败。首种子虽通过全部预设标准，双种子复验未通过，因此整体修复仍未完成。原评价指标、阈值和全部阴性结果保留；audit未打开，自动轮廓不是专家解剖标注。

本版基于 2026-08-04 冻结快照补充导航、路径映射和 Step18 聚合表，没有新增实验或改变冻结结论。

最终生成模型为 **Step16C Stage2，seed 20260727**；Stage1 seeds 为 20260724、20260725。采样参数为 Stage1 DDIM100/CFG1.5、Stage2 DDIM100/CFG1.0，解码器为 Step14D highres_c2_s64。身份见 [models/README.md](../models/README.md)。

| 环节 | 权威记录 | 最终结论 |
|---|---|---|
| Stage2 冻结选择 | [晋级记录](../evidence/aggregate/original_tree/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE2_TWO_SEED_PROMOTION.json) | 双 seed 门禁通过，按冻结规则选择 20260727 |
| 一次性生成测试 | [最终 gate](../evidence/aggregate/original_tree/ultra/16c_multiscale_latent_diffusion/final_test/evaluation/step16c_stage2_final_test_gate/STAGE2_FINAL_TEST_GATE.json) | 16 例数值及人工 gate 通过；人工 gate 不是独立专家盲审 |
| Step18 下游验证 | [最终结论](../evidence/aggregate/original_tree/ultra/18_downstream_validation/evaluation/step18_primary_step16c_final_closure/FINAL_CONCLUSION_ZH.md) · [五组聚合表](../evidence/aggregate/original_tree/ultra/18_downstream_validation/evaluation/step18_primary_step16c_final_closure/paper_primary_table.csv) | 5 组 × 3 seed；28 个合成样本没有改善真实测试分割，Recall 下降 |
| Step20 合成集 | [最终 gate](../evidence/aggregate/original_tree/ultra/20_generation_parameter_evaluation/evaluation/step20_new_synthetic_v1_audit/NEW_SYNTHETIC_SET_GATE.json) | 224 样本，112 conditioned + 112 null，baseline 参数保留 |
| Step21 内部补充 | [最终汇总](../evidence/aggregate/original_tree/ultra/21_top_journal_validation/evaluation/step21_step16c_internal_supplement_complete/STEP16C_INTERNAL_SUPPLEMENT_COMPLETE_ZH.md) | 条件局部性、双变体重复性得到支持，同时存在全局形态偏差与尾部风险 |

Step18 的 Step16C / real-only Dice 为 0.3083 / 0.3108，差 −0.0025，95% CI [−0.0413, 0.0356]。不得宣称下游获益。Step19 保留为消融及阴性结果，不替代 Step16C。独立外部泛化、专家盲审、临床级真实性、正式隐私保证及广泛多 seed 稳健性均未建立。

Step21 未重用 BONBID test；这不表示此前 Step16C / Step18 从未使用锁定测试集。Stage READMEs 中的“当前状态”可能是历史阶段状态，以本入口及最终记录为准。

## 文件导航与资产范围

- [证据路径映射说明](EVIDENCE_PATH_MAP.md)及[完整映射 CSV](../release_metadata/EVIDENCE_PATH_MAP.csv)。冻结 JSON 中的原路径和哈希保持不变。
- [复现顺序](REPRODUCIBILITY_MAP.md)。本包不能独立运行完整训练/推理，仍需受控数据和权重。
- MRI、权重、latent、生成图、montage、病例表及未审核的论文稿件仍不进入公开包。项目拥有者可使用包外 `Step16C_Private_Asset_Index_20260920/README_ZH.md` 定位这些资产；私人索引不能随本包公开。
- 许可证、作者信息和 DOI 等公开发布收尾仍须完成，见 [发布清单](../PUBLIC_RELEASE_CHECKLIST.md)。


### 第十五轮已实施并启动，尚无质量结果

直接用途内侧强度实现已完成：同4056参数、原192更新/目标与源变体顺序，从零训练paired=P、generated=G，外侧强度/位移共享；保留固定输入位移坐标。三项服务器CPU测试通过（0.174秒），覆盖原强度对照精确映射、非零14的函数容量映射、用途输出及梯度隔离、零初始化、原生折合、累计上限和保护区；运行入口语法通过。评估器和补充检查相对14只替换模型导入/构造，指标逻辑逐字一致。

正式流水线已在服务器启动，4fit×2用途真实输入检查通过：原强度对照与零初始化/原生折合差均0，非零14参数映射最大差2.38e-7；用途输出/梯度及外侧保护检查通过。当前已进入首种子192更新训练，之后执行原12tune完整筛查。第十四轮非零参数合并的浮点映射仅在结构检查中容许2e-6误差；原强度对照、保护区和原生折合仍要求精确一致，质量门槛未改。第十五轮尚无性能结果，当前对外性能结论仍依据已完成第十四轮：部分工程指标改善，但未通过全部标准，正式模型未替换，第二种子/audit保持封闭。

第十五轮首种子192更新已完成，用时428.20秒，4056参数全部从零训练；源/变体顺序与14逐项一致，原AE头和固定矩阵不变，预定4fit×配对/两个生成变体的保存原生输出折合差0。末次权重已进入原12tune完整评估，尚无质量验收结果。

第十五轮完整筛查及独立记录复算已完成：配对边界/原强度对照0.996418和全图多样性最低比0.944838两项失败；原扩展、病灶/局部性及latent保持检查通过。详见修复实验记录。固定16fit参数分区诊断两项测试通过，已登记并启动；零新拟合/更新，无新正式候选，第二种子/audit封闭。

固定15分区诊断已完成16/16fit并独立复算：换回14配对内侧强度使15/16例配对边界/图像目标改善，换回14生成内侧强度使16/16例多样性回升。下一原型保留13核心原目标、隔离新增配对残差梯度，并按核心/残差分别裁剪；总4056参数，计划从零192更新，但联合目标、裁剪及计算量改变，须另登记。两项CPU测试通过；真实GPU独立重复反向传播有约2.61e-8差异，新增残差没有改变本次核心梯度。共享实际核心梯度的优化器对照已通过4fit×2变体，不证明历史13逐位复现。尚无正式16训练或新质量结果，原门槛不变。

真实共享梯度优化器对照现已完成8/8步（4fit×2变体），梯度隔离/裁剪更新/生成输出/保护/原生折合检查通过；独立重复反向传播最大差1.19e-7，不能宣称历史13逐位重放。没有保存临时模型权重，尚未登记正式第十六轮。下一步实施新的192步完整筛查，质量门槛全部保持。
