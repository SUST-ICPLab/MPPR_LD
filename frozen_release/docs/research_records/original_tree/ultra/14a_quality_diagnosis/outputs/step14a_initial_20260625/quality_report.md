# Step 14A Quality Diagnosis Report

- created_at: 2026-06-25T20:56:10
- reconstruction_pairs: 4
- generated_samples_measured: 200

## Reconstruction

- recon_mae_mean: 0.044136
- recon_rmse_mean: 0.105341
- recon_pearson_corr_mean: 0.978891
- recon_ssim3d_global_mean: 0.978309
- real_gradient_energy_mean: 0.028941
- recon_gradient_energy_mean: 0.025052

## Generated Samples

- generated_std_mean: 0.499186
- generated_dynamic_range_p01_p99_mean: 1.880452
- generated_foreground_fraction_mean: 0.992245
- generated_gradient_energy_mean: 0.023130

## Decision Flags

- lesion_mae_to_nonlesion_mae_ratio: 2.555538
- lesion_detail_is_weaker_than_global_reconstruction: True
- recon_gradient_energy_ratio: 0.865622
- generated_gradient_energy_ratio_to_real: 0.799214
- recommended_next_step: Step 14B high-quality autoencoder/decoder

## Interpretation

Use this as a bottleneck diagnosis, not as final image-quality validation.
If real-to-reconstruction already loses lesion/detail fidelity, Step 14B should be prioritized before larger diffusion training.
