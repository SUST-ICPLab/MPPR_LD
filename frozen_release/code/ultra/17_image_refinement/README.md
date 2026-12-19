# Step 17: Image Refinement

Purpose: improve image-space texture, boundary sharpness, and local realism
after latent generation is structurally reasonable.

This should not replace the main generator. It is a refinement stage used only
when Step 16 produces plausible anatomy but lacks fine MRI texture.

## Candidate Methods

```text
2.5D U-Net refinement
3D residual refinement network
image-space diffusion refinement
super-resolution / denoising module
```

## Outputs

```text
checkpoints/<run>/best.pt
outputs/<run>/refined_samples/
evaluation/<run>/refinement_metrics.csv
figures/<run>/before_after_refinement.png
```
