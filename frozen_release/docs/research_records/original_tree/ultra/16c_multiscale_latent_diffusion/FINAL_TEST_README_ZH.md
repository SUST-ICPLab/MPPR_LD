# Step16C 一次性最终测试运行说明

## 科学边界

Stage1 和 Stage2 已在验证集上完成双 seed 晋级。以下流程只允许执行一次，用于 16 个从未参与训练、调参或模型选择的固定测试病例。

- 注册协议时只读取病例元数据，不读取测试潜变量、MRI 或病灶掩膜。
- 协议注册后禁止修改 `scripts/` 下任何最终测试相关文件。
- `EXECUTION_STARTED.json` 出现后表示测试数据已经解封；即使数值门控失败，也不得改阈值、模型、采样 seed、DDIM、CFG 后重跑。
- 随机生成结果与某一真实测试图像并非配对预测，禁止报告随机生成到真实图像的 MAE、PSNR 或 SSIM。
- 最终结论必须同时包含冻结阈值的数值审计和三视图人工审阅。

## 运行前检查

先登录服务器并进入环境：

```bash
ssh <SERVER_USER>@<SERVER_HOST>
cd ~/Projects/Generation\ Learning
conda activate infants
```

确认代码和关键产物已经完整上传：

```bash
test -f code/ultra/16c_multiscale_latent_diffusion/evaluation/STAGE2_TWO_SEED_PROMOTION.json
test -f code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage2_qres64_bc40_seed20260727/checkpoints/best.pt
test -f code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_low16_seed20260724/checkpoints/best.pt
test -f code/ultra/16c_multiscale_latent_diffusion/outputs/step16c_stage1_low16_seed20260725/checkpoints/best.pt
test -f code/ultra/14d_64_latent_autoencoder/outputs/step14d_highres_c2_s64_reencoded_latents/reencoded_latents.pt
nvidia-smi
```

确认最终测试目录尚不存在。若已经存在，不要删除，也不要重跑，应先检查其中的协议、回执或失败证据：

```bash
test ! -e code/ultra/16c_multiscale_latent_diffusion/final_test
```

## 第 1 步：注册不可变协议

这一步不会打开测试潜变量或测试 NIfTI：

```bash
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_final_test_register.sh
```

检查输出：

```bash
cat code/ultra/16c_multiscale_latent_diffusion/final_test/STAGE2_FINAL_TEST_PROTOCOL.json
cat code/ultra/16c_multiscale_latent_diffusion/final_test/TEST_SUBJECT_MANIFEST.csv
```

应看到 `status=REGISTERED_BEFORE_TEST_ACCESS`、`test_used_at_registration=false`、16 个 test 病例。协议生成后不要再覆盖上传 Step16C 代码。

## 第 2 步：执行唯一一次测试采样

`SAMPLE_BATCH_SIZE` 只控制显存占用，不改变预先生成的 CPU 初始噪声或科学参数。建议从 1 开始，22 GB 显卡稳定后也可在执行前设为 2。不得在已经产生 `EXECUTION_STARTED.json` 后重新选择 batch size 或重跑。

```bash
DEVICE=cuda \
SAMPLE_BATCH_SIZE=1 \
DATA_ROOT=data-new \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_final_test_sample.sh
```

成功后必须同时存在：

```bash
ls -lh code/ultra/16c_multiscale_latent_diffusion/final_test/samples/step16c_stage2_final_test/
cat code/ultra/16c_multiscale_latent_diffusion/final_test/samples/step16c_stage2_final_test/RUN_RECEIPT.json
```

## 第 3 步：独立数值审计和三视图生成

```bash
DEVICE=cuda \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_final_test_audit.sh
```

查看数值状态：

```bash
cat code/ultra/16c_multiscale_latent_diffusion/final_test/evaluation/step16c_stage2_final_test_gate/STAGE2_FINAL_TEST_AUDIT_STATUS.txt
cat code/ultra/16c_multiscale_latent_diffusion/final_test/evaluation/step16c_stage2_final_test_gate/stage2_final_test_audit_summary.json
```

人工审阅以下三张图的全部 16 行：

```text
stage2_final_test_sagittal.png
stage2_final_test_coronal.png
stage2_final_test_axial.png
```

每行依次为：条件图、真实病例的 AE 重建参考、真实 low-only、oracle+Qres、generated-low-only、end-to-end+Qres。人工判断需关注整体脑形态、边界连续性、伪影、解剖支持匹配和病灶条件响应；不能要求随机样本逐像素复现该行真实病例。

## 第 4 步：记录唯一人工结论

只有数值状态为 `NUMERIC_PASS_REQUIRES_FINAL_VISUAL_REVIEW` 且三视图人工审阅通过时，才能填写 `PASS`：

```bash
DECISION=PASS \
REVIEWER="Jackey" \
NOTE="三视图已逐病例核对：end-to-end 结果整体脑形态连续，未见系统性块状或越界伪影，解剖支持与各自条件一致，病灶条件响应方向合理；同一条件下样本保持合理多样性，因此人工最终门控通过。" \
bash code/ultra/16c_multiscale_latent_diffusion/run_stage2_final_test_record_gate.sh
```

若数值审计失败或人工图像不通过，必须将 `DECISION=FAIL` 并如实写明原因，不能重跑测试或返回验证集调参后再次测试。

最终文件：

```text
code/ultra/16c_multiscale_latent_diffusion/final_test/evaluation/step16c_stage2_final_test_gate/STAGE2_FINAL_TEST_GATE.json
```

## 后续阶段

最终门控完成后，才可进入正式合成数据集导出与 QC，然后固定合成数据清单，最后运行 Step18 下游分割增益实验。外部 dHCP/FeTA 无病灶数据增强分支仍是独立研究分支，不得回写或替换本次已冻结的主线最终测试结果。
