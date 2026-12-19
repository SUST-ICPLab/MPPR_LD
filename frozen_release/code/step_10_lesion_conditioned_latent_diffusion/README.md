# Step 10 Lesion-Conditioned Latent Diffusion

This stage upgrades the Step 9 unconditional latent diffusion baseline into a lesion-mask-conditioned model.

## Goal

```text
Real BONBID-HIE MRI
  -> frozen Step 8 VAE encoder
  -> latent map, default 8 x 16 x 16 x 16

Real lesion mask
  -> crop/pad to VAE image shape
  -> downsample to latent shape, default 1 x 16 x 16 x 16

noisy latent + lesion condition
  -> conditional 3D latent DDPM
  -> sampled latent
  -> frozen Step 8 VAE decoder
  -> lesion-controlled synthetic MRI
```

This is the key Step 10 MVP: prove that the model can move from ordinary generation to lesion-condition-controlled generation.

## 1. Build Lesion-Conditioned Latent Dataset

```bash
bash code/step_10_lesion_conditioned_latent_diffusion/run_build_lesion_conditions.sh
```

Equivalent explicit command:

```bash
python code/step_10_lesion_conditioned_latent_diffusion/build_lesion_condition_dataset.py \
  --latent-path code/step_9_latent_diffusion/latent_dataset/latents.pt \
  --data-root data-new \
  --output-dir code/step_10_lesion_conditioned_latent_diffusion/lesion_conditioned_dataset
```

Expected output:

```text
code/step_10_lesion_conditioned_latent_diffusion/lesion_conditioned_dataset/
  lesion_conditioned_latents.pt
  lesion_condition_metadata.csv
  lesion_condition_dataset_summary.json
```

## 2. Train Lesion-Conditioned Latent DDPM

Recommended first run:

```bash
EPOCHS=1000 BATCH_SIZE=8 MODEL_CHANNELS=64 TIMESTEPS=1000 LEARNING_RATE=2e-4 DEVICE=cuda \
bash code/step_10_lesion_conditioned_latent_diffusion/run_train_lesion_conditioned_ldm.sh
```

For a short smoke test:

```bash
EPOCHS=2 BATCH_SIZE=2 MODEL_CHANNELS=16 TIMESTEPS=20 DEVICE=cpu RUN_NAME=smoke OVERWRITE=1 \
bash code/step_10_lesion_conditioned_latent_diffusion/run_train_lesion_conditioned_ldm.sh
```

By default each launch creates a timestamped run:

```text
code/step_10_lesion_conditioned_latent_diffusion/outputs/
  latest_run.txt
  lesion_cond_ldm_bc64_bs8_t1000_<timestamp>/
    run_config.json
    training_history.json
    latent_normalization.pt
    checkpoints/
      best.pt
```

If `RUN_NAME` is provided, it is used as the readable prefix and the timestamp is still appended:

```text
RUN_NAME=lesion_cond_ldm_1000ep_bs8_mc64
-> outputs/lesion_cond_ldm_1000ep_bs8_mc64_YYYYMMDD_HHMMSS/
```

The training objective is the standard diffusion noise-prediction loss:

```text
Ldiffusion = MSE(epsilon_pred(z_t, t, lesion_condition), epsilon)
```

The lesion mask is downsampled to latent resolution and concatenated to the noisy latent as an additional channel.

## 3. Sample With Lesion Conditions

Use the latest Step 10 checkpoint and the first 8 real lesion conditions:

```bash
bash code/step_10_lesion_conditioned_latent_diffusion/run_sample_lesion_conditioned_ldm.sh
```

Use a readable sample prefix while still preserving each output with a timestamp:

```bash
SAMPLE_NAME=lesion_cond_samples NUM_SAMPLES=8 \
bash code/step_10_lesion_conditioned_latent_diffusion/run_sample_lesion_conditioned_ldm.sh
```

Sample specific conditions:

```bash
CONDITION_INDICES=0,1,2,3 NUM_SAMPLES=4 \
bash code/step_10_lesion_conditioned_latent_diffusion/run_sample_lesion_conditioned_ldm.sh
```

Sample repeatedly from one condition:

```bash
CONDITION_INDICES=6 NUM_SAMPLES=8 \
bash code/step_10_lesion_conditioned_latent_diffusion/run_sample_lesion_conditioned_ldm.sh
```

Use a new lesion mask file as the condition:

```bash
CONDITION_MASK=data-new/BONBID_HIE/lesion_masks/069_lesion.nii.gz NUM_SAMPLES=4 \
bash code/step_10_lesion_conditioned_latent_diffusion/run_sample_lesion_conditioned_ldm.sh
```

Zero-condition control:

```bash
ZERO_CONDITION=1 NUM_SAMPLES=4 \
bash code/step_10_lesion_conditioned_latent_diffusion/run_sample_lesion_conditioned_ldm.sh
```

Expected output:

```text
code/step_10_lesion_conditioned_latent_diffusion/samples/<run_name>/
  sampled_latents.pt
  sampling_config.json
  generated_mri/
    sample_000.nii.gz
    sample_001.nii.gz
```

## How To Use In The Paper

This stage supports the claim that lesion masks provide controllable pathology constraints.

Recommended comparisons:

```text
Step 9 unconditional LDM:
  Does it generate plausible MRI?
  Can it control lesion location or lesion size? Expected answer: no.

Step 10 lesion-conditioned LDM:
  Does changing the lesion mask change generated lesion-region appearance?
  Are non-lesion regions relatively stable for repeated samples?
  Is lesion-region intensity/texture more consistent with real BONBID-HIE lesions?
```

Recommended figures:

```text
Column 1: input lesion mask
Column 2: generated MRI, sample seed A
Column 3: generated MRI, sample seed B
Column 4: real MRI with same lesion mask, if available
Column 5: Step 9 unconditional sample for contrast
```

## Current Scope

Step 10 intentionally uses only lesion-mask conditioning. Anatomy / brain-mask conditioning belongs to Step 11, and lesion-aware attention plus counterfactual pair generation belong to later stages.
