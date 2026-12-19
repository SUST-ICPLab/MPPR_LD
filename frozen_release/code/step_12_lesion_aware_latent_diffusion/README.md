# Step 12 Lesion-Aware Conditioned Latent Diffusion

Step 12 is an improvement experiment after Step 11.

Step 11 completed training and sampling, but QC showed:

```text
non-lesion regions became smoother / more stable
lesion-region contrast became weaker than Step 10
brain morphology and texture artifacts were still visible
```

Therefore Step 12 should not simply train Step 11 longer. It changes the conditioning mechanism.

## Method Change

Step 11:

```text
concat noisy latent + lesion + foreground at input only
```

Step 12:

```text
multi-scale condition encoder
lesion channel up-scaled before condition encoding
foreground channel down-weighted before condition encoding
lesion-weighted diffusion loss
```

The goal is to reduce condition dilution from the broad foreground mask and force the U-Net to pay more attention to the small lesion channel.

## Smoke Test

```bash
EPOCHS=2 BATCH_SIZE=2 MODEL_CHANNELS=16 TIMESTEPS=20 DEVICE=cpu RUN_NAME=smoke OVERWRITE=1 \
bash code/step_12_lesion_aware_latent_diffusion/run_train_lesion_aware_ldm.sh
```

## Formal Training

Recommended first formal run:

```bash
EPOCHS=600 BATCH_SIZE=8 MODEL_CHANNELS=64 TIMESTEPS=1000 LEARNING_RATE=2e-4 DEVICE=cuda \
RUN_NAME=lesion_aware_ldm_600ep_bs8_mc64 \
bash code/step_12_lesion_aware_latent_diffusion/run_train_lesion_aware_ldm.sh
```

Do not use the final epoch by default. Use `checkpoints/best.pt` for sampling.

## Sampling After Training

```bash
DIFFUSION_CHECKPOINT=code/step_12_lesion_aware_latent_diffusion/outputs/<run>/checkpoints/best.pt \
VAE_CHECKPOINT=code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt \
CONDITION_INDICES=0 \
NUM_SAMPLES=8 \
SAMPLE_NAME=step12_idx0_repeat8_full \
bash code/step_12_lesion_aware_latent_diffusion/run_sample_lesion_aware_ldm.sh
```

Zero-condition control:

```bash
DIFFUSION_CHECKPOINT=code/step_12_lesion_aware_latent_diffusion/outputs/<run>/checkpoints/best.pt \
VAE_CHECKPOINT=code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt \
ZERO_CONDITION=1 \
NUM_SAMPLES=8 \
SAMPLE_NAME=step12_zero_repeat8 \
bash code/step_12_lesion_aware_latent_diffusion/run_sample_lesion_aware_ldm.sh
```

## Conditions For Moving To The Next Training Phase

Move from Step 12 to a later architecture only if all of the following have been done:

```text
1. Training completed and best.pt exists.
2. Sampling is completed for idx0, idx3, and zero-condition controls.
3. Three-view QC montage shows fewer block/checkerboard artifacts than Step 11.
4. Step12 lesion-region contrast is not worse than Step10 on idx0 and idx3.
5. Step12 foreground consistency is not worse than Step11.
6. Repeated sampling diversity remains nonzero and does not collapse.
```

If Step 12 improves lesion contrast but still has artifacts, move to a cleaner decoder / sampling strategy.
If Step 12 does not improve lesion contrast, move to explicit lesion-aware attention or cross-attention rather than more epochs.
