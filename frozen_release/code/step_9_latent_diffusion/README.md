# Step 9 Unconditional Latent Diffusion Baseline

This stage trains the first diffusion baseline in frozen Step 8 VAE latent space.

## Goal

```text
Real BONBID-HIE MRI
  -> frozen 3D VAE encoder
  -> latent map, default 8 x 16 x 16 x 16
  -> unconditional DDPM
  -> sampled latent map
  -> frozen 3D VAE decoder
  -> synthetic MRI
```

This is a baseline. Its role is to test whether an unconditional latent diffusion model can generate plausible neonatal brain MRI without lesion or anatomy controls.

## 1. Build Latent Dataset

```bash
bash code/step_9_latent_diffusion/run_build_latents.sh
```

Recommended explicit command:

```bash
python3 code/step_9_latent_diffusion/build_latent_dataset.py \
  --vae-checkpoint result/step8-success/checkpoints/best.pt \
  --output-dir code/step_9_latent_diffusion/latent_dataset \
  --datasets BONBID_HIE \
  --splits train \
  --batch-size 2 \
  --device cuda \
  --latent-source mu
```

## 2. Train Unconditional Latent DDPM

```bash
bash code/step_9_latent_diffusion/run_train_unconditional_ldm.sh
```

Recommended first run:

```bash
EPOCHS=1000 BATCH_SIZE=8 MODEL_CHANNELS=64 TIMESTEPS=1000 LEARNING_RATE=2e-4 DEVICE=cuda \
bash code/step_9_latent_diffusion/run_train_unconditional_ldm.sh
```

By default each launch creates a new timestamped run directory, for example:

```text
code/step_9_latent_diffusion/outputs/
  latest_run.txt
  uncond_ldm_20260622_184500_bc64_bs8_t1000/
    run_config.json
    training_history.json
    latent_normalization.pt
    checkpoints/
```

Use a fixed run name only when you intentionally want a named experiment:

```bash
RUN_NAME=uncond_ldm_v1 \
EPOCHS=1000 BATCH_SIZE=8 MODEL_CHANNELS=64 TIMESTEPS=1000 LEARNING_RATE=2e-4 DEVICE=cuda \
bash code/step_9_latent_diffusion/run_train_unconditional_ldm.sh
```

If the named output already exists, choose another `RUN_NAME` or pass `OVERWRITE=1` intentionally.

If GPU memory is comfortable and you want smoother gradient estimates, try:

```bash
BATCH_SIZE=16 MODEL_CHANNELS=64
```

If GPU memory is tight:

```bash
BATCH_SIZE=4 MODEL_CHANNELS=48
```

## 3. Sample

```bash
python3 code/step_9_latent_diffusion/sample_unconditional_latent_diffusion.py \
  --vae-checkpoint result/step8-success/checkpoints/best.pt \
  --num-samples 8 \
  --device cuda
```

This uses `code/step_9_latent_diffusion/outputs/latest_run.txt` by default and writes samples to a matching folder under `code/step_9_latent_diffusion/samples/`.

Or with the launcher:

```bash
bash code/step_9_latent_diffusion/run_sample_unconditional_ldm.sh
```

To sample a specific run:

```bash
DIFFUSION_CHECKPOINT=code/step_9_latent_diffusion/outputs/uncond_ldm_v1/checkpoints/best.pt \
OUTPUT_DIR=code/step_9_latent_diffusion/samples/uncond_ldm_v1 \
bash code/step_9_latent_diffusion/run_sample_unconditional_ldm.sh
```

## Expected Outputs

```text
code/step_9_latent_diffusion/latent_dataset/
  latents.pt
  latent_metadata.csv
  latent_dataset_summary.json

code/step_9_latent_diffusion/outputs/<run_name>/
  run_config.json
  training_history.json
  latent_normalization.pt
  checkpoints/

code/step_9_latent_diffusion/samples/<run_name>/
  sampled_latents.pt
  generated_mri/
  sampling_config.json
```

## How To Use In The Paper

This baseline supports the claim that unconditional generation is not enough for controllable lesion synthesis. After sampling, evaluate:

```text
1. visual plausibility of generated MRI
2. diversity
3. intensity distribution compared with real BONBID-HIE
4. whether lesion location/size/severity can be controlled
```

The expected limitation is lack of lesion controllability, which motivates lesion-conditioned latent diffusion in the next stage.
