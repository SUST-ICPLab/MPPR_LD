# Step22：服务器背景与形态诊断

**最新结论（第十九轮已通过本次全部工程验收，并完成真实推理接入）**：两个训练种子均通过12tune、12例封闭适配audit的原始/扩展/补充检查与独立记录复算。审计集背景误差下降43.94%/43.96%，生成自动ASD下降7.45%/7.45%；逐例全图多样性最低保留95.79%/95.92%。病灶保护、条件局部性、最差值/固定失败计数、原latent Q/低频均通过。4fit×5输入真实推理与原评估逐值一致，正式加载入口1fit×5输入也完全一致。固定使用审计前指定的seed20260920修复层，原Step16C/AE权重不覆盖。边界带多样性下降仍需披露；本结论限于原定工程范围，自动边界不是专家标注，历史预训练病例不是外部泛化人群。

[本轮结果与解释](../../../docs/server_debug_20260920/SERVER_DEBUG_REPORT_ZH.md)

[修复实验和验收进展](../../../docs/server_debug_20260920/REPAIR_EXPERIMENTS_ZH.md)

本分支是 Step16C 冻结后新增的探索性诊断与修复实验。现已发现旧 support 测量中真实/生成强度尺度及零填充处理不一致，不能直接将旧体积差解释为脑体积扩大。剩余边界及阈值拓扑差异仍需研究。实验候选与冻结模型身份分开，训练完成不等于修复成功。

## 环境与输入

使用原项目 `infants` 环境中的 PyTorch、numpy、pandas、scipy、nibabel 和 Pillow。必须提供包含受控资产的原项目根目录，数据位于其 `data-new/`，历史权重、train/val latent、生成图和清单位于其 `code/ultra/`。

输出必须放入公开代码包外的新私人目录。代码会校验冻结 AE、Stage2、dataset 哈希，拒绝覆盖已有主诊断输出。不要把私人输出目录随公开代码提交。

## 运行顺序

```bash
export ASSET_ROOT='/path/to/original/project'
export PRIVATE_ROOT='/path/to/new/private/step22_run'
export PYTHON_BIN='/path/to/infants/bin/python'
export OUT_DIR="$PRIVATE_ROOT/diagnosis"
bash code/ultra/22_structure_repair/run_diagnosis.sh

"$PYTHON_BIN" -B code/ultra/22_structure_repair/scripts/audit_support_semantics.py \
  --asset-root "$ASSET_ROOT" --out "$PRIVATE_ROOT/semantics"
"$PYTHON_BIN" -B code/ultra/22_structure_repair/scripts/audit_harmonized_morphology.py \
  --asset-root "$ASSET_ROOT" --out "$PRIVATE_ROOT/morphology"
"$PYTHON_BIN" -B code/ultra/22_structure_repair/scripts/compile_diagnosis.py \
  --asset-root "$ASSET_ROOT" --diagnosis "$PRIVATE_ROOT/diagnosis" \
  --morphology "$PRIVATE_ROOT/morphology" --out "$PRIVATE_ROOT/compiled"
"$PYTHON_BIN" -B code/ultra/22_structure_repair/scripts/check_decoder_gradient.py \
  --asset-root "$ASSET_ROOT" --out "$PRIVATE_ROOT/GRADIENT_SMOKE.json"
"$PYTHON_BIN" -B -m unittest discover -s code/ultra/22_structure_repair/tests -v
```

诊断默认执行四个预先按真实病灶体积选择的训练来源 oracle，DDIM100/CFG1.0、FP32、variant-0 配对噪声。可用 `ORACLE_COUNT=0` 仅做 R/A/G，但汇总脚本需要完整四例 oracle 诊断结果。0/1 例仅用于局部调试，不用于完整分支报告。

`server_diagnosis.py` 原始 SUMMARY 的 oracle 子集 G 为双变体中位数；正式配对噪声比较请使用 `compile_diagnosis.py` 输出的 `oracle_matched_variant0`，它严格比较 G0/O。

所有结构区域来自来源 support 代理，不能视为独立组织标注；空间副本只是显式处理后工作网格，不恢复原扫描坐标；反向传播检查没有优化器更新。详见结果报告的边界说明。

## 配对解码末端实验

`repair_decoder_trial.py` 只更新最后 Conv3d 的 649 个参数。模型目标是实际配对 MRI 强度；来源 support 代理只确定加权区域，不用作组织分类标签，也不强制背景归零。原始损失的系数与冻结 AE 配置核对一致，冻结编码器的常数 KL 项省略。

56 个历史 train 来源按病灶体积四分层划为 32 fit、12 tune、12 audit。原预训练模型已见过这些病例；这些划分仅隔离新增适配，不构成独立全流程验证。旧 val/test 不用于本轮选择。

```bash
export TRIAL_DIR="$PRIVATE_ROOT/repair01"
"$PYTHON_BIN" -B code/ultra/22_structure_repair/scripts/repair_decoder_trial.py prepare \
  --asset-root "$ASSET_ROOT" --trial "$TRIAL_DIR"
bash code/ultra/22_structure_repair/run_repair_screen.sh
"$PYTHON_BIN" -B code/ultra/22_structure_repair/scripts/summarize_repair_trial.py \
  --trial "$TRIAL_DIR" --split tune --seed 20260920 --out "$PRIVATE_ROOT/REPAIR_TUNE_AGGREGATE.json"
```

协议在训练前写入私人目录，三组均为 6 轮、192 次更新、相同顺序及学习率，固定末次权重；B1 为原损失对照，B2 加配对远背景/组织/病灶误差，B3 再加边界带误差。固定工程筛查标准同时要求配对边界改善、生成迁移以及病灶/内部组织/多样性/条件响应保持。它们不是经临床验证的非劣界值。没有候选全部通过时，不开启 audit，不以延长训练或降低标准制造成功。

私人输出含逐病例特征、权重和病例表；只有去身份的来源聚合统计可进入公开目录。`summarize_repair_trial.py` 同时检查组间预算、来源顺序与权重身份，并输出按来源重采样的描述性区间。

## 局部边界适配实验

首轮未通过后，`repair_gated_trial.py` 用来源 support 轮廓定义允许修改的局部区域，病灶及邻域硬保护。需要全分辨率 support/lesion 条件，不是无条件替换解码器。原 AE 完全冻结，新增 649 参数零初始化修正层。`run_gated_screen.sh` 需要设置 `ASSET_ROOT`、`TRIAL_DIR`（新目录）、`PARENT_TRIAL`（首轮目录）和 `PYTHON_BIN`。

独立于训练算子的自动轮廓指标、外侧绝对误差、最差值和固定失败计数纳入新增筛查；`independent_boundary_metrics.py` 的轮廓不是专家金标准。检查实际 latent 的 Q 与低频保持；不能将 latent 保持推及解码影像低频。

## 后续机制实验与诊断

`repair_sideaware_trial.py` 分离边界内外输出；`repair_gradient_trial.py` 检验配对局部导数；`repair_geometry_trial.py` 检验显式几何输入。五轮的协议、预算、失败原因与聚合证据集中在修复实验记录，当前没有可晋级候选。

第五轮沿用的 `B1_original` 槽位实际为几何消融对照，两组损失相同，均含配对边界 L1。对照来自第三轮 B3，几何通道权重补零；不能把该对照称为原损失组。`check_conditional_safety.py` 的补充保护项不能覆盖原验收失败。

`diagnose_edge_position.py` 先 register 再 evaluate，在同一组预定 8 个 fit 来源上比较 7 个固定法向位移，并用冻结 B0 阈值分解自动轮廓变化。位移保持原修改区域、病灶保护与 0.15 强度上限；共同位移只按 fit 配对边界 L1 选择。它没有优化器更新，不读取 tune/audit 影像，也不形成可部署候选。逐例结果写入私人目录，只有去身份聚合结果可进入代码包。

`diagnose_correction_transfer.py` 在相同 8 例上交叉应用配对重建的预测修正量或真实残差，比较生成侧原生修正与两个反事实参照；另保留生成图到真实图的受限强度 oracle。需要先 register，所有参照保持原门控、幅度限制和保护区。该诊断使用配对特征或真实强度等额外信息，不能作为推理入口或修复成功证据。

`repair_generated_trial.py` / `run_generated_screen.sh` 为第六轮：冻结同一几何适配结构，只增加 fit 生成图的外侧强度与局部平均边界损失。`PREVIOUS_TRIAL` 指向第五轮，`TRIAL_DIR` 必须是新私人目录；流程依次登记、缓存 32 个 fit 来源的两个生成变体、检查实际梯度、固定训练、tune 评价及原门槛筛选。对照逐值复用第五轮 B3，两组代表相同优化器更新数，但计算量不等。不能把生成强度或局部平均监督解释成专家解剖约束。补充保护项在缓存前登记，全部候选仍须通过完整主验收。

`diagnose_generated_conflict.py`、`diagnose_side_mixing.py` 在固定 8 个 fit 来源上检查梯度冲突、饱和及跨边界梯度质量，均不更新参数。第七轮 `repair_separated_trial.py` / `run_separated_screen.sh` 仅把粗尺度均值限制在同一侧可修改区域；对照为第六轮 B3，复用第六轮带哈希的生成特征。第六轮完整筛查未通过，第七轮状态以实验记录及私人 `SELECTION.json` 为准。

`diagnose_linear_capacity.py` 用固定 ridge 求解检查现有线性卷积的可行性。现有 32 个 fit 来源按偶/奇位置再分 16/16；不读取 tune/audit 图像、不选择正则系数、不追加优化迭代。其目标包含受限真实内侧纹理，只作诊断；私人解析权重不得晋级。`tests/test_linear_capacity.py` 检查稀疏设计与原 Conv3d（含边界填充）的数值一致性、门控逆变换和 ridge 偏置处理。

`repair_nonlinear_trial.py` / `run_nonlinear_screen.sh` 为第八轮架构消融，复用第七轮同侧损失和生成特征。原线性支路增加 8 隐藏通道的局部 SiLU 支路，总 6778 参数；初始修正为零，保护合同不变。第七轮对照映射为线性参数加零输出非线性分支。`check_nonlinear_safety.py` 只包装模型构造，沿用旧补充指标与门槛，并额外登记封装和模型实现哈希。参数数与计算量不匹配，优化更新数和输入顺序匹配。

第八轮已完成且未通过。`diagnose_nonlinear_branch.py` 在固定 8 个 fit 来源上移除已学非线性分支，不重新拟合，检查其实际贡献。`diagnose_spatial_moments.py` 先 register 后 evaluate，比较同侧均值损失和加入中心化一阶残差矩后的固定图像空间修正方向。两个诊断均不更新模型、不读 tune/audit，不形成可部署候选；空间诊断使用来源真实强度，必须作为 oracle 证据标注。

`repair_moment_trial.py` / `run_moment_screen.sh` 为第九轮：同第七轮线性架构，只增加生成侧同侧中心化一阶残差矩约束。`PREVIOUS_TRIAL` 指第七轮，另需 `DIAGNOSTIC_RESULT` 指向完成的 fit 诊断。脚本在训练前登记补充检查，按原门槛训练、评价、筛选、核验、聚合并检查补充保护；不自动打开 audit。

第九轮已完成且未通过，数值与局部变异损失见实验记录；没有自动晋级、追加训练或开放 audit。

`diagnose_intensity_basis.py` 用同样来源/样本/目标的固定 ridge 对照检查显式解码灰度分段线性特征与门控交互。先 register 后 evaluate，仅在原 fit 内 16/16 求解和检查。解析目标含真实内侧纹理，私人诊断权重不得晋级；不读取 tune/audit、不选择折点、不追加优化器更新。

`diagnose_normal_transport.py` 在固定 8 个 fit 来源上检验空间可变的法向位移，并分解内外、距离及曲率区域的剩余误差。位移使用真实残差，属于 oracle，仅作机制诊断。固定阻尼、位移与强度上限，无超参搜索，无 tune/audit 读取；先 register 后 evaluate。

`diagnose_transport_prediction.py` 在 fit 内 16/16 检查 oracle 位移能否由推理可用特征预测；固定匹配 ridge 对照只差七个显式几何/输出中心特征。检查病例不向预测函数传来源真实强度。它不是正式修复候选，仍须先 register 后 evaluate，逐例及权重留在私人目录。

`diagnose_hybrid_transport.py` 将第七轮预测强度修正与解析预测位移作固定 1:1 的改变量叠加，并限制累计强度上限。只检查同一批 fit-check 来源，不搜索混合权重，不追加拟合，不读 tune/audit；真实强度只评分。该组合属于自适应机制诊断，不能直接晋级。

`repair_transport_trial.py` / `run_transport_screen.sh` 为第十轮强度/法向位移双头，从零训练，使用第七轮相同损失与更新数。原支持域提供法向，两个修改经过一次累计 0.15 tanh 上限。零位移采样差精确为零；训练前核对实际对照映射，`check_transport_safety.py` 沿用原补充指标并提供模型/法向构造。早期烟雾失败与重登记目录须按实验记录区分，不能计作模型效果。

第十轮正式筛查已结束，仍因相对对照收益不足与自动 ASD 改善不足未通过，具体见修复实验记录。`diagnose_transport_branch.py` 固定 8 个 fit 来源、生成变体 0，通过复制模型并分别置零一头检查分支贡献；使用原 forward，检查保护与累计上限，不修改冻结模型、不训练、不读取 tune/audit。先 register 后 evaluate，输出为私人诊断目录；只有聚合 RESULT 可以脱敏同步。

`diagnose_transport_recombination.py` 固定重组旧强度头与新位移头并替换为每侧平均位移；`diagnose_transport_objective.py` 在零初始化/末态比较原目标梯度与残差局部方向。均为fit-only零更新诊断。第十一轮 `repair_supervised_transport_trial.py` / `run_supervised_transport_screen.sh` 在原双头架构和预算下增加显式位移标签，`PREVIOUS_TRIAL` 指第十轮正式目录，`DIAGNOSTIC_RESULT` 指位移目标诊断 RESULT。先通过全套测试与实际梯度烟雾检查再训练；补充检查在训练前登记，全部旧门槛保留。

第十一轮已完成且未通过。`diagnose_transport_cap.py` 固定16个fit-check来源、原第七轮强度与解析位移，隔离合并/限幅公式的影响；不重新拟合、访问tune/audit或选择候选。传入 `--trial` 第七轮及 `--transport` 已完成位移预测诊断目录，先register后evaluate。

`diagnose_transport_fit.py` 在相同强度头/限幅下比较解析、第十轮和第十一轮位移及标签拟合；`diagnose_residual_transport.py` 固定16/16fit划分、相同采样和ridge，比较原始与扣除既有强度后的位移标签，并要求重算原解析权重一致。均不读取tune/audit或产生已验收候选。

残差标签对照未支持新训练；`diagnose_transport_interactions.py` 在原线性设计上增加27个由推理可用特征与局部响应相乘得到的固定特征，保持同采样/标签/ridge及输出合并，仅作fit可行性诊断。

响应交互对照已完成，生成ASD的小幅收益伴随配对和背景指标变差，不进入正式训练。`diagnose_profile_alignment.py` 固定8个fit来源，以归一化5点法向灰度曲线估计0、±0.5、±1体素位移；真实强度参与对齐，属于oracle可行性诊断。与原残差位移在统一单次tanh累计上限下比较，并列各自与第七轮强度的组合。传入 `--trial` 第七轮及私人 `--out`，先register后evaluate；不读取tune/audit。

曲线oracle已完成，组合有收益但不优于原残差oracle；`diagnose_profile_prediction.py` 固定原16/16fit划分和解析设计，只替换位移标签，验证推理可用特征能否预测曲线位移。传入第七轮 `--trial`、原解析预测目录 `--transport`、曲线oracle目录 `--profile` 和新私人 `--out`；先register后evaluate。检查阶段真实强度仅评分，不进入预测。必须重算原解析权重一致；此阶段不等同于正式候选或完整验收。

曲线标签可预测性对照已完成且未支持新训练：生成ASD/B0由原标签0.949895变为0.953666，配对ASD由0.919144变为0.949236；原权重精确复现，保护/上限通过。

`diagnose_branch_transfer.py` 检查共同与配对/生成分别求解的原残差位移映射，并交叉应用分支权重。原16/16fit划分、样本、权重和ridge固定，必须复现原共同系数；所有臂共用第七轮强度和单次tanh。分支分别求解合计参数翻倍，观察数减半，不是等容量比较或正式候选。传入第七轮 `--trial`、原解析预测 `--transport` 和新私人 `--out`，先register后evaluate；仅fit。

分支对照已完成：配对ASD改善，但边界相对第七轮仅改善2.50%。`diagnose_branch_gradients.py` 在第十一轮零/末态、8个fit来源、2个生成变体上检查原目标的原始参数梯度；结果指向边界内侧位移差异，不是全面梯度冲突或Adam更新重演。两项梯度测试通过。

`diagnose_branch_sides.py` 复用共同和分支权重，固定切换内侧或外侧位移，不重新拟合。传入第七轮 `--trial`、分支诊断 `--branch`、梯度诊断 `--gradient` 和私人 `--out`，先register后evaluate。必须复现旧逐来源指标且未切换一侧输出精确不变，仍不是新模型验收。

固定内外侧组合已完成：内侧区分保留几乎全部ASD收益，外侧区分帮助很小；仍是fit诊断。第十二轮 `repair_branch_transport_trial.py` / `run_branch_transport_screen.sh` 只拆分重建/生成内侧位移，强度和外侧共享，总3380参数，从零192更新。`PREVIOUS_TRIAL` 指第十一轮，`DIAGNOSTIC_RESULT` 指固定内外侧组合RESULT。

本轮模型必须显式传入 `purpose=paired`（重建）或 `purpose=generated`（生成的条件/null及所有变体）；无默认用途，禁止按患者/数据划分路由。`evaluate_branch_transport.py` 和 `check_branch_transport_safety.py` 保留原评估指标、扩展及补充门槛并显式传递用途；`verify_branch_transport_trial.py` 在原校验基础上核对新架构、路由及累计上限。三项新合成测试及真实4fit烟雾检查通过；两用途对照最大差0。第十二轮首种子完整筛查已结束：自动ASD改善5.10%达到原门槛，但配对边界/第七轮为0.984762，未达到0.95；扩展/补充检查通过，仍不晋级。


`compare_transport_trials.py` 对两轮完整调试评估作逐来源描述性比较，首先要求B0和原强度对照所有数值指标复现。第十一/十二轮四组基线/对照最大差均为0。它不改变筛选标准，也不读取audit。

`diagnose_branch_recombination.py` 固定原8fit来源、生成变体0，比较第十二轮完整模型、换回第十一轮内侧位移/强度、换回第七轮强度及交换重建/生成内侧权重。其他权重和单次累计上限不变；无新训练或拟合。传入第十一轮 `--previous`、第十二轮 `--trial` 及私人 `--out`，先register后evaluate。实际验证映射第十一轮forward、内侧替换不改变外侧输出，并把配对边界绝对误差按内/外/保护区贡献拆开。空区域贡献为0而非虚构均值；这些贡献总和必须等于整体边界L1。


固定模块替换已完成：第十一轮forward精确复现，内侧替换外侧不变。换旧内侧/交换用途削弱收益；换旧强度未补足配对边界相对第七轮的5%改善。下一步拟核查第十二轮已学位移与原分支解析预测的fit误差，尚未实施；不因此启动第十三轮或开放audit。


`diagnose_branch_fit.py` 固定原16fit-check、现有共同/分支解析位移系数和第十二轮强度，对比原模型、仅强度、共同解析位移、分支解析位移、仅替换内侧解析位移。原控制07/B0仍作为参照。传入第十二轮 `--trial`、分支解析目录 `--branch`、已完成固定换头目录 `--recombination` 和新私人 `--out`，先register后evaluate。

逐输入要求独立组合函数精确复现第十二轮forward；只换内侧时外侧精确不变。位移评分同时用原解析标签及正式torch监督权重，分别报告内/外侧误差、幅度、方向和饱和率；MRI只评分，不进入预测。两项测试覆盖输出复现/保护和三轴已知小位移。解析系数只拟合16例，第十二轮见过全部32fit，且clamp/tanh及目标不同，不能将差异单独归因为优化器或泛化。当前运行中，无新拟合/训练。


固定第十二轮强度的位移预测比较已完成：只替换解析内侧的配对边界/第七轮为0.959663、生成ASD/B0为0.946916；仍是fit诊断。实际forward精确复现，外侧不变，位移误差与正式监督损失在两用途各16/16例下降。不能据此直接宣称优化器或训练步数为根因。

`diagnose_branch_activation.py` 使用相同解析内侧系数分别经过clamp和正式tanh，保留第十二轮强度/外侧/累计上限，并审计NumPy与torch位移标签在可修改边界的误差分布和原监督权重下的影响。传入第十二轮 `--trial`、分支解析 `--branch`、已完成固定预测 `--fit` 及私人 `--out`，先register后evaluate。必须逐来源复现前一诊断四臂指标、直接内侧系数替换的tanh输出及未修改外侧。零拟合/零更新；当前运行中。

变换审计已完成：匹配正式tanh后，解析内侧的配对边界/第七轮为0.959906，生成ASD/B0为0.946736；两用途各16/16例监督损失仍下降。旧图像指标和直接正式forward最大差0；标签数值差异在原监督权重下不超过1.88e-7，不能解释当前预测差距。

`diagnose_branch_objective.py` 比较上述两个固定tanh端点的完整原训练损失，并在第十二轮计算沿现有解析内侧参数方向的各分量导数。传入第十二轮 `--trial`、原分支解析 `--branch`、已完成变换审计 `--activation` 及私人 `--out`，先register后evaluate。原16fit-check、生成变体0，零拟合/零更新、不搜索步长、不访问tune/audit。复现端点边界/外侧L1及正式监督损失，核验未修改外侧、保护/上限、固定权重和总梯度可加性。两项测试通过；当前已登记并启动。


完整目标诊断已完成：配对/生成总损失在两用途各16例均下降，当前沿解析参数方向的总导数全部为负；这排除了该固定方向上普遍的目标抵消，尚不证明实际Adam更新不足。

`diagnose_branch_conditioning.py` 仅从原16fit-solve的输入、gate和B0法向导数建立每用途676维加权二阶矩，固定RMS归一化、ridge0.001和不惩罚截距；标签不进入矩阵构造。以同16来源的完整目标平均梯度比较普通/预条件方向，两者按同一原始预测RMS归一化后，在原16fit-check比较导数。传入第十二轮 `--trial`、原分支解析 `--branch`、已完成完整目标 `--objective` 及私人 `--out`，先register后evaluate。无权重更新/步长搜索，不读tune/audit；矩阵和梯度保留私人目录。两项条件矩阵测试通过，当前已登记并启动。


输入条件性审计已完成：矩阵满秩但相关性很强，同一采样预测RMS下预条件总导数在两用途各16/16检查来源都更负；完整损失复现最大差0，零权重更新。

第十三轮 `repair_conditioned_transport_trial.py` / `run_conditioned_transport_screen.sh` 保持第十二轮原生推理架构和3380可训练参数，只将内侧参数写为固定 `beta=B theta` 坐标；B来自原16fit-solve输入统计，无目标系数初始化。`PREVIOUS_TRIAL` 指第十二轮，`CONDITIONING_DIR` 指已完成输入条件性诊断。原损失、从零192更新、源/变体顺序、门槛和保护合同保持；AdamW与裁剪在新内侧坐标执行，额外矩阵运算使计算量不同。训练后保存原生卷积，正式评估直接复用原显式用途入口；`verify_conditioned_transport_trial.py` 独立重算固定矩阵折合，再调用完整旧校验。两项新测试及真实4fit×2用途检查通过，初始输出与原生模型精确一致，当前正在训练；第二种子/audit封闭。


第十三轮完整筛查已结束，唯一失败主项为配对边界/第七轮=0.961220（要求≤0.95）；生成ASD/B0=0.942905，背景误差/B0=0.718592。扩展和补充检查通过，但全图多样性下降4.21%、可修改边界下降15.62%，不晋级。原生输出折合及保存权重重算精确一致，原Q/低频和保护检查通过。与第十二轮匹配比较已完成，基线/对照最大差0；详见实验记录。

`diagnose_paired_inner_calibration.py` 固定第十三轮的位移和外侧强度，只在原16fit-solve用固定ridge拟合一个配对内侧强度残差，在16fit-check检查。原25通道3³输入加截距，676系数，原gate²权重/RMS归一化/ridge0.001；目标是原单次tanh的逆变换减去已预测强度与空间改变量。MRI只作拟合标签与评分，不进入预测。传入第十三轮 `--trial`、资产目录 `--asset-root` 和新私人 `--out`，先register后evaluate。一次解析拟合、零优化器更新；核验原forward组成、未修改外侧/保护及累计上限，兼看原配对图像目标。两项测试通过，当前已登记并启动。此处没有生成结果或新模型验收；无第十四轮或audit开放。


配对内侧强度诊断已完成：16/16fit，32768样本、一次676系数解析拟合，原始组成及forward最大差0，外侧/保护/上限通过。边界/第七轮由0.961373降至0.949203，但仅10/16例边界改善、9/16例配对图像目标改善；无生成或正式候选结果。下一方向为配对专用内侧强度残差头（额外676参数），沿用原单次上限与192更新从零训练，完整重新检查生成端；尚未实施或启动第十四轮。


### 第十四轮：配对专用内侧强度残差分支已启动

已实现 `repair_paired_intensity_trial.py` 与 `run_paired_intensity_screen.sh`。在第十三轮基础上增加676参数的25→1内侧强度分支，总4056参数；显式paired且gate>0时加入原始改变量，再统一经过原0.15tanh上限。generated直接走原分支，不连接新增头。全部可训练参数从零开始，原6epochs/192更新、损失、AdamW、裁剪和源/变体顺序不变，固定输入位移矩阵逐字复制。额外参数使计算量及配对有效正则/裁剪不同；共享头仍联合重训，不能承诺跨轮生成输出不变。

独立新评估和补充检查仅替换模型导入及构造，原指标计算不变；新校验器核验4056参数结构、用途隔离及原生折合后调用全部原门槛。三项服务器CPU测试通过：非零旧模型到新结构精确映射与生成梯度排除；单次累计上限；零/非零固定坐标原生折合与用途梯度隔离。运行入口语法通过。

服务器已启动prepare→真实4fit×2用途检查→训练→12tune评估→筛选→完整核验→汇总→补充保护→逐病例前轮对照的流程。`PREVIOUS_TRIAL` 为repair13，`DIAGNOSTIC_DIR` 为已完成配对内侧强度诊断；所有输出留在私人repair14。尚无第十四轮质量结果。所有验收门槛不变，失败不开放第二种子/audit；正式模型未替换。

真实4fit×2用途检查已通过：非零第十三轮映射、原强度对照、零初始化及原生折合均精确一致；新增强度头的生成输出/梯度排除与外侧/保护约束通过。当前已进入首种子192更新训练，尚无质量结果。

第十四轮首种子训练已完成：192更新、4056参数，用时570.34秒；原AE头及固定输入矩阵不变。预定4fit×配对/两个生成变体的原生输出折合最大差0。末次权重进入12例完整质量评估，尚无第十四轮验收结果；不得以训练完成替代修复成功。


第十四轮已完成且未通过：配对边界/原强度对照0.970068（要求≤0.95），全图多样性最小比0.947979（要求≥0.95）；其余原主项、扩展尾部、病灶/局部性及latent保持检查通过。全图/可修改边界多样性中位下降4.60%/17.15%。详细证据见修复实验记录，第二种子/audit仍封闭。

`diagnose_paired_intensity_coupling.py` 先register后evaluate，传入`--trial`第十四轮、`--previous`第十三轮、资产根及新私人`--out`。固定原16fit-check与两个生成变体，比较原13/14、新增配对强度置零/移入13，以及14的共享强度或位移换回13；零拟合、零更新，无比例搜索，不读取tune/audit。检查原输出映射、额外分支的生成/外侧排除和原保护/累计上限；同时测配对原目标、边界分区、生成自动边界/背景及双变体差异。它是机制诊断，不直接晋级这些组合，也不能证明单一训练因果。

固定第十四轮分支分解的两项测试通过；原16fit-check×配对/两个生成变体的机制诊断已登记并启动，尚无结果。零新拟合、零优化更新，第二种子/audit继续封闭。


固定第十四轮分支分解已完成16/16fit：去除额外头使16/16例配对边界变差，换回13共享强度使16/16例多样性回升但ASD13/16例变差；位移替换对多样性的影响较小。全部原映射、用途/外侧隔离、保护/累计上限和源权重身份检查通过，逐来源汇总独立复算一致。下一候选方向为同4056参数的直接用途内侧强度映射，全部从零原192更新，保留共享外侧及位移坐标；不导入固定组合权重。第十五轮已实施并启动，尚无质量结果，第二种子/audit封闭。

### 第十五轮已实施并启动，尚无质量结果

直接用途内侧强度实现已完成：同4056参数、原192更新/目标与源变体顺序，从零训练paired=P、generated=G，外侧强度/位移共享；保留固定输入位移坐标。三项服务器CPU测试通过（0.174秒），覆盖原强度对照精确映射、非零14的函数容量映射、用途输出及梯度隔离、零初始化、原生折合、累计上限和保护区；运行入口语法通过。评估器和补充检查相对14只替换模型导入/构造，指标逻辑逐字一致。

正式流水线已在服务器启动，4fit×2用途真实输入检查通过：原强度对照与零初始化/原生折合差均0，非零14参数映射最大差2.38e-7；用途输出/梯度及外侧保护检查通过。当前已进入首种子192更新训练，之后执行原12tune完整筛查。第十四轮非零参数合并的浮点映射仅在结构检查中容许2e-6误差；原强度对照、保护区和原生折合仍要求精确一致，质量门槛未改。第十五轮尚无性能结果，当前对外性能结论仍依据已完成第十四轮：部分工程指标改善，但未通过全部标准，正式模型未替换，第二种子/audit保持封闭。

第十五轮首种子192更新已完成，用时428.20秒，4056参数全部从零训练；源/变体顺序与14逐项一致，原AE头和固定矩阵不变，预定4fit×配对/两个生成变体的保存原生输出折合差0。末次权重已进入原12tune完整评估，尚无质量验收结果。

第十五轮完整筛查及独立记录复算已完成：配对边界/原强度对照0.996418和全图多样性最低比0.944838两项失败；原扩展、病灶/局部性及latent保持检查通过。详见修复实验记录。固定16fit参数分区诊断两项测试通过，已登记并启动；零新拟合/更新，无新正式候选，第二种子/audit封闭。

固定15分区诊断已完成16/16fit并独立复算：换回14配对内侧强度使15/16例配对边界/图像目标改善，换回14生成内侧强度使16/16例多样性回升。下一原型保留13核心原目标、隔离新增配对残差梯度，并按核心/残差分别裁剪；总4056参数，计划从零192更新，但联合目标、裁剪及计算量改变，须另登记。两项CPU测试通过；真实GPU独立重复反向传播有约2.61e-8差异，新增残差没有改变本次核心梯度。共享实际核心梯度的优化器对照已通过4fit×2变体，不证明历史13逐位复现。尚无正式16训练或新质量结果，原门槛不变。

真实共享梯度优化器对照现已完成8/8步（4fit×2变体），梯度隔离/裁剪更新/生成输出/保护/原生折合检查通过；独立重复反向传播最大差1.19e-7，不能宣称历史13逐位重放。没有保存临时模型权重，尚未登记正式第十六轮。下一步实施新的192步完整筛查，质量门槛全部保持。


`diagnose_isolated_paired_residual.py`先register后evaluate，传入第十六轮`--trial`、第十三轮`--previous`、原配对校准目录`--calibration`、资产根及新私人`--out`。原16fit-check上的固定残差端点/目标方向诊断，两项测试通过，已登记启动；无新拟合/优化、调参集或audit访问、权重晋级。


`run_conditioned_residual_screen.sh`为第十七轮入口。新目录依次登记、保护协议、实际输入检查、从零训练、12tune、原验收、独立实现核验、补充保护及16/13对照；不能对已有目录重跑覆盖。环境变量与16相同，`DIAGNOSTIC_DIR`指已完成的残差输入条件化诊断，`ROUTING_SMOKE`指已通过的新参数化共享梯度检查。登记后实现及矩阵哈希冻结，第二种子/audit仅在全部首种子验收通过后另行登记。


`run_conditioned_residual_replication.sh`为17第二种子入口。必须提供首种子全部通过的独立审计与终止记录；另建`CONTROL_TRIAL`，`CONTROL_REFERENCE`指实际07。重新训练对照并验证无损映射，复用冻结17实现训练20260921，评估/选择/核验/汇总/补充保护写入带SEED20260921的新文件。首种子记录不覆盖；入口不访问audit，不自动替换模型。


原第二种子入口在已完成对照训练后的转换检查存在共享类引用错误，其登记版本保留。仅在该已记录终止状态下运行`resume_conditioned_residual_replication.sh`（增加`FAILED_EXIT`），捕获原强度类完成精确转换，再继续候选训练与原评估步骤；不能从头重跑控制训练或覆盖已有复验结果。


`diagnose_seed_sensitivity.py`先register后evaluate，固定原16fit病例与两个种子的权重，诊断残差/内部/外部分支差异。两份独立复算是必要输入，输出仅进入私人新目录。`audit_conditioned_residual.py`在实际失败记录上已验证拒绝开放audit。`structure_repair_inference.py`提供显式用途和128³源支持/保护病灶条件的推理接口原型，两项测试通过，尚未完成真实输入集成，不能作为已晋级模型。


固定双种子分支诊断已完成；`complete_seed_sensitivity_summary.py`只修复原终止作业的标量汇总，保留其代码/退出及完整分数。新`diagnose_outer_diversity_conditioning.py`检查零更新方向；首次作业的CPU/GPU归约复现中止已定位，`resume_outer_diversity_diagnostic.py`复用已完成计算，按原NumPy指标精确复现后继续。`conditioned_outer_core.py`只是尚未登记训练的原型，CPU测试通过不代表质量通过。


第十八轮入口`run_balanced_core_screen.sh`先登记/补充安全协议，再做4fit×2变体8步真实规则检查，随后从零首种子训练、原评估/选择、新训练记录验证、完整补充安全及与17比较。`repair_balanced_core_trial.py`只改变外侧训练坐标及双目标梯度规则，仍导出原生4056结构；`verify_balanced_core_trial.py`独立折合新坐标并调用原质量门槛。临时smoke权重不保存；正式首种子未独立确认通过前不启动第二种子，audit封闭。


第十九轮已通过双种子封闭审计和真实推理接入。当前可用入口与输入合同见[第十九轮推理使用说明](INFERENCE_ZH.md)，历史实验状态不替代本文顶部最新结论。
