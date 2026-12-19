# Step 13: Controlled Counterfactual Sampling

This step does not train a new model. It tests whether the Step 12 lesion-aware
conditioned latent diffusion model responds specifically to lesion-mask changes.

## Scientific question

Does Step 12 mainly generate stable neonatal brain anatomy, or does changing the
lesion condition produce localized changes in the generated lesion region while
preserving non-lesion foreground anatomy?

## Main experiment

Use the same foreground / weak-anatomy condition and change only the lesion
condition:

```text
foreground index 0 + lesion index 0
foreground index 0 + lesion index 3
foreground index 0 + zero lesion
```

Each counterfactual group shares:

```text
same foreground condition
same initial diffusion noise
same reverse-step stochastic noise
```

This makes paired differences easier to interpret as condition-driven rather
than sampling-noise-driven.

## Stricter control experiment

The implementation also generates a control group:

```text
same lesion condition
different foreground / weak-anatomy conditions
```

This tests whether foreground conditioning produces broader anatomical changes
than lesion conditioning. The evaluator also separates:

```text
lesion-union region
non-lesion foreground interior
non-lesion foreground boundary band
```

This is important because visual difference maps can be dominated by brain-edge
changes even when the lesion condition has a measurable local effect.

## Outputs

```text
code/step_13_counterfactual_sampling/samples/<run>/
  generated_mri/
  sampled_latents.pt
  sampling_config.json

code/step_13_counterfactual_sampling/evaluation/<run>/
  counterfactual_pair_metrics.csv
  counterfactual_summary.json
  counterfactual_report.md

code/step_13_counterfactual_sampling/figures/<run>/
  counterfactual_montage.png
```

## Start command on this Windows / Anaconda machine

Run from the project root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File code/step_13_counterfactual_sampling/run_step13_counterfactual_sampling.ps1
```

This uses:

```text
python
```

which has CUDA-enabled PyTorch on this machine.

To run a smaller smoke test first:

```powershell
powershell -ExecutionPolicy Bypass -File code/step_13_counterfactual_sampling/run_step13_counterfactual_sampling.ps1 -ForegroundIndices "0" -LesionIndices "0,3" -NumRepeats 1
```

## Start command on Linux / bash

Run from the project root:

```bash
CONDA_ENV=base \
DIFFUSION_CHECKPOINT=code/step_12_lesion_aware_latent_diffusion/outputs/lesion_aware_ldm_600ep_bs8_mc64_20260624_161142/checkpoints/best.pt \
VAE_CHECKPOINT=code/step_8_3d_vae/step8-success-best-output/checkpoints/best.pt \
FOREGROUND_INDICES=0,3 \
LESION_INDICES=0,3 \
NUM_REPEATS=4 \
INCLUDE_FOREGROUND_SWAP_CONTROL=1 \
SEED=20260624 \
DEVICE=cuda \
bash code/step_13_counterfactual_sampling/run_step13_counterfactual_sampling.sh
```

If the Step 8 VAE checkpoint path differs on your machine or server, override
`VAE_CHECKPOINT`.

## Interpretation

Step 13 supports lesion-specific controllability only if:

```text
lesion_union_abs_change > nonlesion_foreground_abs_change
localization_ratio > 1
interior_localization_ratio > 1
lesion_focus_fraction is meaningfully above the lesion volume fraction
visual difference maps concentrate near the changed lesion masks
```

If `boundary_change_is_present` is true, report that visual differences still
contain brain-boundary/global residuals and are not perfectly localized.

Use conservative wording:

```text
synthetic counterfactual lesion-effect map
```

Do not claim real causal evidence from synthetic pairs.
