# Step 10 Status

## Completed

Step 10 lesion-conditioned latent diffusion has been implemented as an independent, reproducible experiment stage.

Implemented files:

```text
build_lesion_condition_dataset.py
train_lesion_conditioned_latent_diffusion.py
sample_lesion_conditioned_latent_diffusion.py
run_build_lesion_conditions.sh
run_train_lesion_conditioned_ldm.sh
run_sample_lesion_conditioned_ldm.sh
README.md
```

## Verified Data

Built lesion-conditioned latent dataset:

```text
code/step_10_lesion_conditioned_latent_diffusion/lesion_conditioned_dataset/lesion_conditioned_latents.pt
```

Summary:

```text
num_cases: 78
latent_shape: 8 x 16 x 16 x 16
condition_shape: 1 x 16 x 16 x 16
condition_mean: 0.0208399855
condition_nonzero_fraction: 0.0268930290
lesion_fraction_image_mean: 0.0210632667
```

## Verification Runs

CPU smoke test:

```text
run: code/step_10_lesion_conditioned_latent_diffusion/outputs/smoke
epochs: 2
batch_size: 2
model_channels: 16
timesteps: 20
epoch 1: train_noise_mse=1.034140, val_noise_mse=1.002743
epoch 2: train_noise_mse=1.001082, val_noise_mse=0.998875
```

End-to-end sample from CPU smoke checkpoint:

```text
code/step_10_lesion_conditioned_latent_diffusion/samples/smoke/generated_mri/sample_000.nii.gz
```

Full-size CUDA configuration smoke test:

```text
run: code/step_10_lesion_conditioned_latent_diffusion/outputs/cuda_smoke
epochs: 1
batch_size: 8
model_channels: 64
timesteps: 1000
epoch 1: train_noise_mse=1.008849, val_noise_mse=0.903039
```

## Recommended Formal Training

Use the Anaconda base environment or set `CONDA_ENV=base` when running through bash:

```bash
CONDA_ENV=base EPOCHS=1000 BATCH_SIZE=8 MODEL_CHANNELS=64 TIMESTEPS=1000 LEARNING_RATE=2e-4 DEVICE=cuda \
bash code/step_10_lesion_conditioned_latent_diffusion/run_train_lesion_conditioned_ldm.sh
```

`RUN_NAME` is now a readable prefix. The code automatically appends a timestamp:

```text
RUN_NAME=lesion_cond_ldm_1000ep_bs8_mc64
-> outputs/lesion_cond_ldm_1000ep_bs8_mc64_YYYYMMDD_HHMMSS/
```

Direct Windows/PowerShell command:

```powershell
& 'python' code\step_10_lesion_conditioned_latent_diffusion\train_lesion_conditioned_latent_diffusion.py `
  --conditioned-latent-path code\step_10_lesion_conditioned_latent_diffusion\lesion_conditioned_dataset\lesion_conditioned_latents.pt `
  --output-dir code\step_10_lesion_conditioned_latent_diffusion\outputs `
  --run-name lesion_cond_ldm_1000ep_bs8_mc64 `
  --epochs 1000 `
  --batch-size 8 `
  --model-channels 64 `
  --time-dim 256 `
  --timesteps 1000 `
  --learning-rate 2e-4 `
  --device cuda
```

After formal training, sample:

```powershell
& 'python' code\step_10_lesion_conditioned_latent_diffusion\sample_lesion_conditioned_latent_diffusion.py `
  --vae-checkpoint result\step8-success\checkpoints\best.pt `
  --condition-indices 0,1,2,3 `
  --num-samples 4 `
  --device cuda
```

## Research Meaning

This step is the lesion-conditioned MVP:

```text
Step 9: z_t -> predicted noise
Step 10: z_t + lesion mask condition -> predicted noise
```

It is scientifically useful because it directly tests whether a lesion mask can constrain generated pathology location and extent. The next step should add a weak anatomy condition, such as brain mask or coarse tissue map, after this lesion-conditioned model has a stable formal run.
