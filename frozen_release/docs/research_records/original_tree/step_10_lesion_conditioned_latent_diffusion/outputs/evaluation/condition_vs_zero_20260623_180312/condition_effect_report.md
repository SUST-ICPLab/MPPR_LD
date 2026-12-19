# Step 10 Condition Effect Evaluation

- generated_at: 2026-06-23T18:03:17
- zero_dir: `code\step_10_lesion_conditioned_latent_diffusion\outputs\samples\zero_condition_control_20260623_175426`

## Summary

### lesion_cond_idx0_repeat8_20260623_174922

- subject_id: `010`
- condition_index: `0`
- mask_fraction: 0.062908
- conditioned mask_minus_nonmask mean: 0.789447
- zero mask_minus_nonmask mean: 0.944824
- delta conditioned-zero contrast: -0.155377
- conditioned abs contrast mean: 0.789447
- zero abs contrast mean: 0.944824
- conditioned voxelwise std mean: 0.129409
- zero voxelwise std mean: 0.071885

### repeat_condition_003_subject028_small_lesion_20260623_175229

- subject_id: `028`
- condition_index: `3`
- mask_fraction: 0.012584
- conditioned mask_minus_nonmask mean: 0.968631
- zero mask_minus_nonmask mean: 0.952611
- delta conditioned-zero contrast: 0.016021
- conditioned abs contrast mean: 0.968631
- zero abs contrast mean: 0.952611
- conditioned voxelwise std mean: 0.113805
- zero voxelwise std mean: 0.071885

## Interpretation

This report compares generated samples with lesion conditioning against zero-condition samples under the same lesion mask region.
A nonzero delta in mask/non-mask contrast suggests that the lesion condition changes image statistics in the target region.
This is a necessary but not sufficient test for clinically accurate lesion controllability; visual QC and downstream lesion-focused metrics are still required.
