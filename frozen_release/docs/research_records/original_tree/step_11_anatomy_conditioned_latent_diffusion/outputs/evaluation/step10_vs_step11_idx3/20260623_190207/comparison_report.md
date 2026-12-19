# Step 10 vs Step 11 Sample Comparison

- created_at: 2026-06-23T19:02:11
- step10_dir: `code\step_10_lesion_conditioned_latent_diffusion\outputs\samples\repeat_condition_003_subject028_small_lesion_20260623_175229`
- step11_dir: `code\step_11_anatomy_conditioned_latent_diffusion\samples\step11_idx3_repeat8_full_20260623_185124`

## Key Metrics

### step10

- foreground_dice_proxy mean: 0.947367
- lesion_minus_nonlesion_foreground mean: 0.968631
- nonmask_std mean: 0.515831
- voxelwise_std_global: 0.113805
- voxelwise_std_foreground: 0.113805

### step11

- foreground_dice_proxy mean: 0.899637
- lesion_minus_nonlesion_foreground mean: 0.301704
- nonmask_std mean: 0.313041
- voxelwise_std_global: 0.109649
- voxelwise_std_foreground: 0.116345

## Delta: Step 11 - Step 10

- foreground_dice_proxy: -0.047730
- lesion_minus_nonlesion_foreground: -0.666927
- nonmask_std: -0.202790
- voxelwise_std_global: -0.004156
- voxelwise_std_foreground: 0.002540

## Caution

These are proxy metrics computed from generated MRI intensities and reference masks.
They should be interpreted together with visual QC rather than used as standalone proof of clinical controllability.
