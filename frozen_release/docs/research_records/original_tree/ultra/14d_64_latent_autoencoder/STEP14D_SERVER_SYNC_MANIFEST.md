# Step14D 服务器同步清单

更新时间：2026-07-22

服务器当前报错是因为 Step14D wrapper 已同步，但共享 Step14C 核心脚本仍是旧版本。推送时至少覆盖下面 4 个共享文件，并同步整个 Step14D 目录。

## 必须覆盖的共享核心文件

```text
code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py
code/ultra/14c_high_resolution_autoencoder/scripts/evaluate_highres_autoencoder.py
code/ultra/14c_high_resolution_autoencoder/scripts/summarize_14c_ablation.py
code/ultra/14c_high_resolution_autoencoder/scripts/export_highres_latents.py
```

这些文件包含：

- `spatial_downsample={2,4,8}`；
- `--gradient-accumulation-steps`；
- Step14D 的 2× spatial downsample 模型构造；
- validation summary 的 `--split-label`；
- 2×/4× high-resolution latent export。

## 必须同步的 Step14D 目录

```text
code/ultra/14d_64_latent_autoencoder/
```

不要只同步 `run_train_step14d.sh`，否则 wrapper 会调用旧的共享训练核心并再次出现 `invalid choice: 2`。

## 服务器端同步后验证

```bash
cd ~/Projects/Generation\ Learning

python code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py --help | grep -E "spatial-downsample|gradient-accumulation"
```

预期必须包含：

```text
--spatial-downsample {2,4,8}
--gradient-accumulation-steps
```

再验证 Step14D audit wrapper：

```bash
python code/ultra/14d_64_latent_autoencoder/scripts/audit_preprocessing_contract.py --help | head
```

## 本地 SHA256 生成命令

在 Windows PowerShell 本地执行：

```powershell
$files = @(
  "code/ultra/14c_high_resolution_autoencoder/scripts/train_highres_autoencoder.py",
  "code/ultra/14c_high_resolution_autoencoder/scripts/evaluate_highres_autoencoder.py",
  "code/ultra/14c_high_resolution_autoencoder/scripts/summarize_14c_ablation.py",
  "code/ultra/14c_high_resolution_autoencoder/scripts/export_highres_latents.py"
)
Get-FileHash $files -Algorithm SHA256 | Format-Table Path,Hash
```

服务器推送完成后，可以在服务器运行同样的 `sha256sum` 对比这些 hash。

## 同步完成后的第一条训练命令

确认 parser 已经显示 `{2,4,8}` 后，才运行：

```bash
ARM=highres_c1_s64 \
RUN_NAME=step14d_smoke_c1_s64 \
EPOCHS=1 PATIENCE=1 \
BATCH_SIZE=4 GRADIENT_ACCUMULATION_STEPS=1 \
BASE_CHANNELS=24 SEED=20260722 DEVICE=cuda \
OVERWRITE=1 \
bash code/ultra/14d_64_latent_autoencoder/run_train_step14d.sh
```

## 本地文件 SHA256（2026-07-22）

上传后可在服务器用 `sha256sum` 对照：

```text
train_highres_autoencoder.py  87945CA54BABC85E59EFC2A8409C2FCEB46F7EB4C89646A6B24DB9C6ECE46434
evaluate_highres_autoencoder.py  C5D74359A81061C5D00B32A00B9E06AD800B0CBF08506A951AE45B3CE70C1D62
summarize_14c_ablation.py  33E1648827E3BFA8FA02C77D077ED510F3B11B504B0E8148E67F2A8744A8DD0B
export_highres_latents.py  DBB1015305C087710CC508F98E33DE6C4846E0DEBC5CAE17DEFBA1A62125790A
```
