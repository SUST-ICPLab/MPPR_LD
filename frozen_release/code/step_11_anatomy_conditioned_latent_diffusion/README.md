# Step 11 Lesion + Weak Anatomy Conditioned Latent Diffusion

This stage continues after Step 10. It keeps the Step 8 VAE frozen and trains only the latent diffusion U-Net.

## Goal

```text
noisy latent z_t
+ lesion mask condition
+ foreground / brain mask condition
-> conditional 3D latent DDPM
-> predicted noise
```

The foreground condition is a weak anatomy prior derived from the non-background region of each MRI and downsampled to latent resolution.

## 1. Build The Step 11 Dataset

```bash
bash code/step_11_anatomy_conditioned_latent_diffusion/run_build_anatomy_conditions.sh
```

Explicit command:

```bash
python code/step_11_anatomy_conditioned_latent_diffusion/build_anatomy_condition_dataset.py \
  --latent-path code/step_9_latent_diffusion/latent_dataset/latents.pt \
  --data-root data-new \
  --output-dir code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset
```

On the server you can also point directly to the BONBID-HIE dataset folder:

```bash
python code/step_11_anatomy_conditioned_latent_diffusion/build_anatomy_condition_dataset.py \
  --latent-path "<PROJECT_ROOT>/code/step_9_latent_diffusion/latent_dataset/latents.pt" \
  --data-root "<PROJECT_ROOT>/data-new/BONBID_HIE" \
  --output-dir code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset
```

Expected output:

```text
code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/
  anatomy_conditioned_latents.pt
  anatomy_condition_metadata.csv
  anatomy_condition_dataset_summary.json
```

The saved condition tensor has shape:

```text
N x 2 x 16 x 16 x 16
channel 0: lesion mask
channel 1: foreground / brain mask
```

## 2. Train Step 11

Recommended formal run:

```bash
EPOCHS=1000 BATCH_SIZE=8 MODEL_CHANNELS=64 TIMESTEPS=1000 LEARNING_RATE=2e-4 DEVICE=cuda \
RUN_NAME=anatomy_cond_ldm_1000ep_bs8_mc64 \
bash code/step_11_anatomy_conditioned_latent_diffusion/run_train_anatomy_conditioned_ldm.sh
```

Short CPU smoke test:

```bash
EPOCHS=2 BATCH_SIZE=2 MODEL_CHANNELS=16 TIMESTEPS=20 DEVICE=cpu RUN_NAME=smoke OVERWRITE=1 \
bash code/step_11_anatomy_conditioned_latent_diffusion/run_train_anatomy_conditioned_ldm.sh
```

Default outputs:

```text
code/step_11_anatomy_conditioned_latent_diffusion/outputs/
  latest_run.txt
  anatomy_cond_ldm_..._<timestamp>/
    run_config.json
    training_history.json
    latent_normalization.pt
    checkpoints/
      best.pt
```

## Recommended Comparison

Use Step 11 as:

```text
Exp 5: lesion + foreground conditioned latent diffusion
```

Compare against:

```text
Exp 3: Step 9 unconditional latent diffusion
Exp 4: Step 10 lesion-conditioned latent diffusion
```

Primary metrics to inspect next:

```text
foreground consistency
brain shape stability
lesion mask-region contrast
zero-condition vs lesion-condition difference
repeated sampling diversity
```

## 3. Sample Step 11

Use the latest Step 11 `best.pt` and sample the first 8 lesion+foreground conditions:

```bash
bash code/step_11_anatomy_conditioned_latent_diffusion/run_sample_anatomy_conditioned_ldm.sh
```

Use the formal 1000-epoch run explicitly:

```bash
DIFFUSION_CHECKPOINT=code/step_11_anatomy_conditioned_latent_diffusion/outputs/anatomy_cond_ldm_1000ep_bs8_mc64_20260623_182726/checkpoints/best.pt \
SAMPLE_NAME=step11_full_best_first8 \
NUM_SAMPLES=8 \
bash code/step_11_anatomy_conditioned_latent_diffusion/run_sample_anatomy_conditioned_ldm.sh
```

Repeat one condition 8 times:

```bash
DIFFUSION_CHECKPOINT=code/step_11_anatomy_conditioned_latent_diffusion/outputs/anatomy_cond_ldm_1000ep_bs8_mc64_20260623_182726/checkpoints/best.pt \
CONDITION_INDICES=0 \
NUM_SAMPLES=8 \
SAMPLE_NAME=step11_idx0_repeat8_full \
bash code/step_11_anatomy_conditioned_latent_diffusion/run_sample_anatomy_conditioned_ldm.sh
```

Zero-condition control:

```bash
DIFFUSION_CHECKPOINT=code/step_11_anatomy_conditioned_latent_diffusion/outputs/anatomy_cond_ldm_1000ep_bs8_mc64_20260623_182726/checkpoints/best.pt \
ZERO_CONDITION=1 \
NUM_SAMPLES=8 \
SAMPLE_NAME=step11_zero_repeat8 \
bash code/step_11_anatomy_conditioned_latent_diffusion/run_sample_anatomy_conditioned_ldm.sh
```

Optional ablations:

```bash
CONDITION_MODE=lesion_only bash code/step_11_anatomy_conditioned_latent_diffusion/run_sample_anatomy_conditioned_ldm.sh
CONDITION_MODE=foreground_only bash code/step_11_anatomy_conditioned_latent_diffusion/run_sample_anatomy_conditioned_ldm.sh
```

Expected output:

```text
code/step_11_anatomy_conditioned_latent_diffusion/samples/<sample_name>_<timestamp>/
  sampled_latents.pt
  sampling_config.json
  generated_mri/
    sample_000.nii.gz
    sample_001.nii.gz
```
