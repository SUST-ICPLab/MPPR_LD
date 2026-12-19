# Step 14B: High-quality Autoencoder

Purpose: train and validate a stronger autoencoder / decoder so downstream
latent diffusion can decode into sharper and more realistic MRI.

Step 14A showed that the current quality bottleneck is already visible in
autoencoder reconstruction: lesion-region error is higher than non-lesion error,
and reconstructed / generated gradient energy is lower than real MRI. Step 14B
therefore upgrades the reconstruction objective before investing in Step 16.

## Implemented Scripts

```text
scripts/train_high_quality_autoencoder.py
scripts/evaluate_autoencoder.py
scripts/export_reencoded_latents.py
```

The training script keeps the Step 8 latent contract by default:

```text
1 x 128 x 128 x 128 MRI
8 x 16 x 16 x 16 latent
1 x 128 x 128 x 128 reconstruction
```

## Objective

```text
weighted reconstruction L1
lesion-region weighting
foreground weighting
gradient preservation loss
high-frequency preservation loss
small KL regularization
```

The training script can reconstruct from either sampled VAE latents or
deterministic `mu` latents:

```text
--reconstruction-latent-source sample
--reconstruction-latent-source mu
```

Use `mu` when the goal is a deterministic decoder aligned with downstream
Step 16 re-encoded latent usage.

## Training Targets

```text
lower reconstruction MAE / MSE
lower lesion-region MAE
lower lesion-boundary MAE
better gradient-energy preservation
better high-frequency detail preservation
better brain tissue contrast
stable latent scale for downstream diffusion
```

## Local Smoke Training

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/14b_high_quality_autoencoder/run_train_high_quality_autoencoder.ps1 `
  -RunName step14b_smoke `
  -Epochs 1 `
  -LimitCases 4 `
  -Device cpu
```

## Full Training

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/14b_high_quality_autoencoder/run_train_high_quality_autoencoder.ps1 `
  -RunName step14b_hq_300ep `
  -Epochs 300 `
  -BatchSize 1
```

Bash:

```bash
RUN_NAME=step14b_hq_300ep \
EPOCHS=300 \
BATCH_SIZE=1 \
DEVICE=cuda \
bash code/ultra/14b_high_quality_autoencoder/run_train_high_quality_autoencoder.sh
```

By default, training warm-starts from:

```text
code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt
```

## Evaluation

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/14b_high_quality_autoencoder/run_evaluate_autoencoder.ps1 `
  -RunName step14b_eval `
  -SaveReconstructions
```

Bash:

```bash
RUN_NAME=step14b_eval \
SAVE_RECONSTRUCTIONS=1 \
bash code/ultra/14b_high_quality_autoencoder/run_evaluate_autoencoder.sh
```

The evaluator reloads the checkpoint, decodes validation cases from `mu`, and
writes:

```text
evaluation/<run>/reconstruction_metrics.csv
evaluation/<run>/evaluation_summary.json
evaluation/<run>/evaluation_report.md
figures/<run>/real_vs_reconstruction.png
```

Primary decision metrics:

```text
mae_mean
rmse_mean
ssim3d_global_mean
gradient_mae_mean
high_frequency_mae_mean
recon_gradient_energy_ratio_mean
lesion_mae_mean
lesion_to_nonlesion_mae_ratio_mean
lesion_boundary_mae_mean
```

## Re-encode Latents

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/14b_high_quality_autoencoder/run_export_reencoded_latents.ps1 `
  -OutputDir code/ultra/14b_high_quality_autoencoder/outputs/reencoded_latents
```

Bash:

```bash
OUTPUT_DIR=code/ultra/14b_high_quality_autoencoder/outputs/reencoded_latents \
bash code/ultra/14b_high_quality_autoencoder/run_export_reencoded_latents.sh
```

Outputs:

```text
outputs/reencoded_latents/reencoded_latents.pt
outputs/reencoded_latents/reencoded_latent_metadata.csv
outputs/reencoded_latents/reencoded_latent_summary.json
```

These latents are the intended Step 16 input after Step 14B passes evaluation.

## Acceptance Gate

Step 14B is worth promoting only if it improves lesion / boundary / high-frequency
metrics relative to Step 8 without degrading global reconstruction stability.
If global scores improve but lesion-boundary metrics do not, continue tuning the
loss weights before moving to Step 16.

## Current Recommended Improvement Run

```bash
python code/ultra/14b_high_quality_autoencoder/scripts/train_high_quality_autoencoder.py \
  --run-name step14b_hq_mu_gradfreq_50ep_bc24 \
  --epochs 50 \
  --batch-size 1 \
  --base-channels 24 \
  --latent-channels 8 \
  --reconstruction-latent-source mu \
  --gradient-loss-weight 1.0 \
  --high-frequency-loss-weight 0.75 \
  --lesion-loss-weight 4.0 \
  --foreground-loss-weight 0.5 \
  --kl-weight 1e-5 \
  --learning-rate 8e-5 \
  --device cuda \
  --warm-start-checkpoint code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt
```
