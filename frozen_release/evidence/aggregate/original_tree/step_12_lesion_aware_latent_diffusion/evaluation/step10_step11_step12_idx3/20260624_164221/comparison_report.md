# Step 10 / Step 11 / Step 12 Sample Comparison

- created_at: 2026-06-24T16:42:33

- step10: `<PROJECT_ROOT>/code/step_10_lesion_conditioned_latent_diffusion/outputs/samples/repeat_condition_003_subject028_small_lesion_20260623_175229`
- step11: `code/step_11_anatomy_conditioned_latent_diffusion/samples/step11_idx3_repeat8_full_20260623_185124`
- step12: `code/step_12_lesion_aware_latent_diffusion/samples/step12_idx3_repeat8_full_20260624_163354`

## Stage Metrics

### step10

- foreground_dice_proxy: 0.947367
- lesion_minus_nonlesion_foreground: 0.968631
- nonmask_std: 0.515831
- global_std: 0.525476
- voxelwise_std_global: 0.113805
- voxelwise_std_lesion: 0.218154

### step11

- foreground_dice_proxy: 0.899637
- lesion_minus_nonlesion_foreground: 0.301704
- nonmask_std: 0.301759
- global_std: 0.307046
- voxelwise_std_global: 0.109649
- voxelwise_std_lesion: 0.383681

### step12

- foreground_dice_proxy: 0.919220
- lesion_minus_nonlesion_foreground: 0.760428
- nonmask_std: 0.497815
- global_std: 0.503171
- voxelwise_std_global: 0.057181
- voxelwise_std_lesion: 0.128435

## delta_step12_minus_step10

- foreground_dice_proxy: -0.028147
- lesion_minus_nonlesion_foreground: -0.208203
- nonmask_std: -0.018016
- voxelwise_std_global: -0.056624
- voxelwise_std_lesion: -0.089719

## delta_step12_minus_step11

- foreground_dice_proxy: 0.019583
- lesion_minus_nonlesion_foreground: 0.458724
- nonmask_std: 0.196056
- voxelwise_std_global: -0.052468
- voxelwise_std_lesion: -0.255247

## Interpretation Rule

Step 12 should only be considered better if lesion contrast improves without foreground consistency, non-mask stability, or repeated-sampling diversity collapsing.
