# Step 10 vs Step 11 Sample Comparison

- created_at: 2026-06-23T19:02:11
- step10_dir: `code\step_10_lesion_conditioned_latent_diffusion\outputs\samples\lesion_cond_idx0_repeat8_20260623_174922`
- step11_dir: `code\step_11_anatomy_conditioned_latent_diffusion\samples\step11_idx0_repeat8_full_20260623_185057`

## Key Metrics

### step10

- foreground_dice_proxy mean: 0.947367
- lesion_minus_nonlesion_foreground mean: 0.789447
- nonmask_std mean: 0.466890
- voxelwise_std_global: 0.129409
- voxelwise_std_foreground: 0.129409

### step11

- foreground_dice_proxy mean: 0.899577
- lesion_minus_nonlesion_foreground mean: 0.093932
- nonmask_std mean: 0.207364
- voxelwise_std_global: 0.075118
- voxelwise_std_foreground: 0.082718

## Delta: Step 11 - Step 10

- foreground_dice_proxy: -0.047790
- lesion_minus_nonlesion_foreground: -0.695515
- nonmask_std: -0.259526
- voxelwise_std_global: -0.054291
- voxelwise_std_foreground: -0.046691

## Caution

These are proxy metrics computed from generated MRI intensities and reference masks.
They should be interpreted together with visual QC rather than used as standalone proof of clinical controllability.
