# Ultra Research Workspace

`code/ultra` is the organized workspace for the remaining high-quality MRI
generation experiments. Earlier folders `step_6` to `step_13` keep the existing
baseline and controllability pipeline. New stricter experiments should be added
inside the numbered folders below.

## Folder Map

```text
13b_controllability_stress/      multi-case controllability stress test
14a_quality_diagnosis/           diagnose image quality bottlenecks
14b_high_quality_autoencoder/    upgrade VAE / decoder reconstruction quality
15_anatomy_conditioning/         build stronger anatomy or pseudo-tissue conditions
16_label_conditioned_diffusion/  train anatomy + lesion conditioned diffusion
17_image_refinement/             image-space refinement / super-resolution
18_downstream_validation/        segmentation utility validation
shared/                          shared configs, utilities, and small helpers
archive/                         inactive cache or obsolete files
```

## Recommended Order

1. Run Step 13b to test whether current lesion control is stable across lesion
   size, pattern, and hemisphere.
2. Run Step 14A to identify whether poor image quality mainly comes from the
   autoencoder, diffusion model, conditioning, or decoder.
3. Build Step 14B high-quality autoencoder before investing in a larger
   diffusion model.
4. Build Step 15 anatomy / tissue conditioning from real labels or carefully
   documented pseudo labels.
5. Train Step 16 anatomy + lesion label-conditioned diffusion as the main
   high-quality controllable generator.
6. Add Step 17 image refinement only after the latent generator has reasonable
   anatomy and lesion placement.
7. Use Step 18 downstream lesion segmentation validation to prove that generated
   MRI improves a real task.

## Current Runnable Step

Step 13b is runnable now:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/13b_controllability_stress/run_ultra_stress_test.ps1 -MaxCases 4 -NumRepeats 1 -SampleName ultra_smoke
```

Server formal run:

```bash
CONDA_ENV=base \
MAX_CASES=12 \
NUM_REPEATS=4 \
SEED=20260624 \
DEVICE=cuda \
bash code/ultra/13b_controllability_stress/run_ultra_stress_test.sh
```
