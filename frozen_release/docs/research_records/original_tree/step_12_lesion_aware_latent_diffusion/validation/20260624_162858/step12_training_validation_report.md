# Step 12 Training Validation

- status: `success_with_late_overfitting`
- run_dir: `code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142`
- best_checkpoint: `code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt`

## Metrics

- epoch_count: 600
- best_epoch: 219
- best_val_weighted_noise_mse: 0.040805
- last_epoch: 600
- last_val_weighted_noise_mse: 0.361513
- first_100_val_mean: 0.243429
- last_100_val_mean: 0.429432

## Checks

- expected_epochs: 600
- epoch_count_ok: True
- last_epoch_ok: True
- best_checkpoint_exists: True
- best_checkpoint_size_bytes: 245729219
- latent_normalization_exists: True
- condition_shape_ok: True
- late_overfitting_flag: True

## Recommendation

Use best.pt for sampling; do not use the final epoch.
