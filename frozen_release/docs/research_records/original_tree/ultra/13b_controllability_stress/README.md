# Step 13b: Controllability Stress Test

Purpose: verify whether Step 13 lesion-condition responsiveness is stable across
different lesion sizes, lesion patterns, and hemispheres.

This step does not train a new generator. It reuses the current best Step 12
checkpoint and Step 13 paired counterfactual sampler.

## Inputs

```text
code/step_12_lesion_aware_latent_diffusion/.../best.pt
code/step_11_anatomy_conditioned_latent_diffusion/anatomy_conditioned_dataset/anatomy_conditioned_latents.pt
code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt
code/step_6_lesion_prior_modeling/outputs/lesion_case_features.csv
```

## Outputs

```text
selection/<run>/selected_cases.csv
samples/<run>/
evaluation/<run>/counterfactual_pair_metrics.csv
evaluation/<run>/ultra_stress_summary.json
evaluation/<run>/ultra_stress_report.md
figures/<run>/counterfactual_montage.png
```

## Local Smoke Test

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/13b_controllability_stress/run_ultra_stress_test.ps1 -MaxCases 4 -NumRepeats 1 -SampleName ultra_smoke
```

## Server Formal Run

```bash
CONDA_ENV=base \
MAX_CASES=12 \
NUM_REPEATS=4 \
SEED=20260624 \
DEVICE=cuda \
bash code/ultra/13b_controllability_stress/run_ultra_stress_test.sh
```

## Pass Criterion

Most `same_foreground_different_lesion` comparisons should have
`localization_ratio > 1` and `interior_localization_ratio > 1`. Failure cases
must be listed by lesion size, pattern, and hemisphere.
