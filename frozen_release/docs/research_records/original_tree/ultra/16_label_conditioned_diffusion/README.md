# Step 16: Label-conditioned Diffusion

Purpose: train the main high-quality controllable generator using anatomy /
tissue condition plus lesion condition.

This step is now initialized with Step 14B high-quality autoencoder latents plus
the existing Step 11 lesion / foreground conditions.

## Implemented Bridge

```text
scripts/build_step16_conditioned_latents.py
scripts/sample_step16_hq_latent_diffusion.py
run_build_step16_conditioned_latents.sh
run_train_step16_from_step12.sh
run_sample_step16_hq_latent_ldm.sh
```

## Inputs

```text
Step 14B high-quality autoencoder latents:
code/ultra/14b_high_quality_autoencoder/outputs/step14b_hq_300ep_bc24_reencoded_latents/reencoded_latents.pt

Step 11 lesion / foreground conditions:
code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt
```

## Conditioned Dataset

Current Step 16 conditioned dataset:

```text
code/ultra/16_label_conditioned_diffusion/conditioned_dataset/step16_conditioned_latents.pt
```

Summary:

```text
num_cases: 78
latent_shape: 8 x 16 x 16 x 16
condition_shape: 2 x 16 x 16 x 16
condition_channel_names: lesion, foreground
latent_source: Step 14B best.pt mu
```

## Build Command

```bash
bash code/ultra/16_label_conditioned_diffusion/run_build_step16_conditioned_latents.sh
```

## Training Command

This first Step 16 pass intentionally reuses the Step 12 lesion-aware diffusion
trainer, but swaps the latent source from the old Step 11 / Step 12 latent space
to the Step 14B high-quality latent space.

```bash
CONDA_ENV=base \
RUN_NAME=step16_hq_latent_ldm_600ep_bs8_mc64 \
EPOCHS=600 \
BATCH_SIZE=8 \
MODEL_CHANNELS=64 \
DEVICE=cuda \
bash code/ultra/16_label_conditioned_diffusion/run_train_step16_from_step12.sh
```

Expected outputs:

```text
code/ultra/16_label_conditioned_diffusion/outputs/<run>/checkpoints/best.pt
code/ultra/16_label_conditioned_diffusion/outputs/<run>/training_history.json
code/ultra/16_label_conditioned_diffusion/outputs/<run>/latent_normalization.pt
```

## Sampling Command

Use the Step 16 diffusion checkpoint with the Step 14B autoencoder decoder:

```bash
CONDA_ENV=base \
DIFFUSION_CHECKPOINT=code/ultra/16_label_conditioned_diffusion/outputs/step16_hq_latent_ldm_600ep_bs8_mc64_20260626_184950/checkpoints/best.pt \
CONDITION_INDICES=0 \
SAMPLE_NAME=step16_idx0_repeat8_full \
NUM_SAMPLES=8 \
SEED=20260626 \
DEVICE=cuda \
bash code/ultra/16_label_conditioned_diffusion/run_sample_step16_hq_latent_ldm.sh
```

Zero-condition control:

```bash
CONDA_ENV=base \
DIFFUSION_CHECKPOINT=code/ultra/16_label_conditioned_diffusion/outputs/step16_hq_latent_ldm_600ep_bs8_mc64_20260626_184950/checkpoints/best.pt \
ZERO_CONDITION=1 \
SAMPLE_NAME=step16_zero_repeat8 \
NUM_SAMPLES=8 \
SEED=20260626 \
DEVICE=cuda \
bash code/ultra/16_label_conditioned_diffusion/run_sample_step16_hq_latent_ldm.sh
```

## Scientific Position

```text
This is a controlled Step 16 candidate, not the final complete anatomy +
pseudo-tissue conditioned model. It tests whether the Step 14B latent space
improves generation quality while keeping the proven Step 12 lesion-aware
conditioning mechanism.
```
