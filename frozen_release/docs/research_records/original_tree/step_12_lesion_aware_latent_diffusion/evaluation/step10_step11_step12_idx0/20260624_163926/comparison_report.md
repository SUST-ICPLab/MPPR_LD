# Step 10 / Step 11 / Step 12 Sample Comparison

- created_at: 2026-06-24T16:39:40

- step10: `code/step_10_lesion_conditioned_latent_diffusion/samples/lesion_cond_idx0_repeat8_20260623_174922`
- step11: `code/step_11_anatomy_conditioned_latent_diffusion/samples/step11_idx0_repeat8_full_20260623_185057`
- step12: `code/step_12_lesion_aware_latent_diffusion/samples/step12_idx0_repeat8_full_20260624_163327`

## Stage Metrics

### step10

- foreground_dice_proxy: 0.947367
- lesion_minus_nonlesion_foreground: 0.789447
- nonmask_std: 0.466890
- global_std: 0.503371
- voxelwise_std_global: 0.129409
- voxelwise_std_lesion: 0.291000

### step11

- foreground_dice_proxy: 0.899577
- lesion_minus_nonlesion_foreground: 0.093932
- nonmask_std: 0.197190
- global_std: 0.208392
- voxelwise_std_global: 0.075118
- voxelwise_std_lesion: 0.225449

### step12

- foreground_dice_proxy: 0.922907
- lesion_minus_nonlesion_foreground: 0.677477
- nonmask_std: 0.488475
- global_std: 0.507217
- voxelwise_std_global: 0.070884
- voxelwise_std_lesion: 0.134628

## delta_step12_minus_step10

- foreground_dice_proxy: -0.024460
- lesion_minus_nonlesion_foreground: -0.111970
- nonmask_std: 0.021586
- voxelwise_std_global: -0.058525
- voxelwise_std_lesion: -0.156373

## delta_step12_minus_step11

- foreground_dice_proxy: 0.023330
- lesion_minus_nonlesion_foreground: 0.583545
- nonmask_std: 0.291285
- voxelwise_std_global: -0.004234
- voxelwise_std_lesion: -0.090821

## Interpretation Rule

Step 12 should only be considered better if lesion contrast improves without foreground consistency, non-mask stability, or repeated-sampling diversity collapsing.
