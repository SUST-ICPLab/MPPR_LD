# Step 18: Downstream Lesion Segmentation Validation

Step 18 tests whether synthetic neonatal HIE MRI improves lesion segmentation.
The primary comparison uses the same real-data split, segmentation architecture,
training budget, validation threshold selection, test cases, and random seeds for
every group.

## Runtime Requirements

The manifest builder and statistical summary use standard Python. Synthetic MRI
generation and segmentation training require the same server environment used by
Steps 12/13, plus:

```text
Python 3.10+
PyTorch with CUDA support
NumPy
SciPy
Matplotlib (optional, only for the final comparison PNG)
```

Run all commands from the project root. The generated manifests use project-
relative paths and are portable between Windows and Linux copies of the same
workspace.

## Primary Groups

```text
real_only
traditional       = real + QC-passed Step 7.1 augmentation
copy_paste        = real + QC-passed Step 7.2 copy-paste
step13            = real + Step 12/13 lesion-conditioned samples
```

`upgraded` and `synthetic_only` manifests are also produced when their inputs are
available, but they are secondary analyses. The current upgraded Step 16 sample
set contains only one lesion condition and should not replace the primary Step 13
group yet.

## Leakage Controls

The manifest builder assigns subjects before adding synthetic data. A synthetic
training sample is accepted only when all recorded sources belong to the
downstream training split:

```text
traditional: source subject must be train
copy-paste: target and donor subjects must both be train
Step 13: foreground and lesion-condition subjects must both be train
Step 16: condition subject must be train
```

Because Step 13 samples already exist, their recorded foreground and lesion
source subjects are reserved for training before val/test cases are finalized.
The builder swaps subjects within the same lesion-volume group when possible, so
split sizes and coarse lesion severity balance are preserved. This reservation
can be disabled with `--allow-generated-sources-in-holdout`, but doing so may
leave the Step 13 training group empty unless samples are regenerated for the
new split.

Every split writes `leakage_report.json`; training refuses to start when this
audit is absent or failed.

By default the holdout is aligned to the Step 12 generator run configuration:
the 66 generator-training cases are divided into downstream train/validation,
the 12 generator-validation cases become downstream test cases, and the four
BONBID-HIE subjects absent from the 78-case latent dataset are also added to the
test set. Results are reported separately for `generator_val` and
`generator_unseen`. The former were not used for generator gradients but were
used for generator checkpoint selection, so the combined result remains an
exploratory rather than external-test claim.

The primary augmented groups are also capped to the same synthetic sample count
by default. Selection is round-robin by source subject, preventing a method with
many repeats of one lesion condition from dominating merely through dataset size.
Use `--allow-unmatched-primary-counts` only for a documented sensitivity analysis.

Important limitation: the existing Step 12/13 generator was trained before the
Step 18 downstream split. Source filtering prevents direct held-out sample reuse,
but a publication-grade external-test claim still requires either generator
retraining per fold or an untouched external test cohort. The default holdout run
is an exploratory downstream utility experiment.

## Recommended Workflow

The scientifically preferred workflow is two-stage: lock the real-data split,
generate new MRI only from training conditions, then rebuild the final matched
manifests. Do not use test masks as generation conditions.

## 1. Lock the Real-data Split

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/18_downstream_validation/run_build_step18_manifests.ps1 `
  -RunName step18_split_20260718
```

Bash:

```bash
CONDA_ENV=base RUN_NAME=step18_split_20260718 \
bash code/ultra/18_downstream_validation/run_build_step18_manifests.sh
```

This first pass creates the locked `subject_split.csv`. The bundled Step13b
stress-test samples may appear in its provisional manifests, but they are not the
recommended final training data because they contain only two foreground cases.

## 2. Generate Train-only Step18 Synthetic MRI

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/18_downstream_validation/run_generate_step18_synthetic.ps1 `
  -ManifestRun step18_split_20260718 `
  -OutputName step18_train_conditions_20260718
```

Bash:

```bash
CONDA_ENV=base \
MANIFEST_RUN=step18_split_20260718 \
OUTPUT_NAME=step18_train_conditions_20260718 \
bash code/ultra/18_downstream_validation/run_generate_step18_synthetic.sh
```

The generator takes every eligible downstream training subject's matched full
`lesion + foreground` condition and generates one new MRI by default. Increase
`SAMPLES_PER_SUBJECT` only as a predeclared sensitivity analysis. It writes
`generated_qc.csv`; final manifests reject samples containing non-finite values,
near-zero variance, or collapsed percentile dynamic range. Inspect representative
NIfTI slices visually before launching segmentation training; numerical QC does
not establish anatomical realism.

## 3. Build Final Matched Manifests

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/18_downstream_validation/run_build_step18_manifests.ps1 `
  -RunName step18_final_20260718 `
  -FixedSubjectSplit code/ultra/18_downstream_validation/datasets/step18_split_20260718/holdout/subject_split.csv `
  -Step18GeneratedConfig code/ultra/18_downstream_validation/datasets/generated/step18_train_conditions_20260718/sampling_config.json
```

Bash:

```bash
CONDA_ENV=base \
RUN_NAME=step18_final_20260718 \
FIXED_SUBJECT_SPLIT=code/ultra/18_downstream_validation/datasets/step18_split_20260718/holdout/subject_split.csv \
STEP18_GENERATED_CONFIG=code/ultra/18_downstream_validation/datasets/generated/step18_train_conditions_20260718/sampling_config.json \
bash code/ultra/18_downstream_validation/run_build_step18_manifests.sh
```

Final output:

```text
datasets/step18_final_20260718/holdout/
  subject_split.csv
  leakage_report.json
  manifest_index.json
  real_only.csv
  traditional.csv
  copy_paste.csv
  step13.csv
  upgraded.csv
  synthetic_only.csv
```

For cross-validation manifests, set `FOLDS=5`. Each fold gets its own
training-source leakage audit. With the current pre-generated Step 13 samples,
the reserved source cases will not appear in any fold's test set; publication-
grade full cross-validation therefore requires regenerating Step 13 samples from
each fold's training subjects.

## 4. Run Primary Experiments

Before the full run, use one seed and a short budget to verify server memory and
I/O. This smoke run is not a scientific result:

```bash
CONDA_ENV=base \
MANIFEST_RUN=step18_final_20260718 \
RUN_NAME=step18_smoke \
EXPERIMENT_GROUPS=real_only \
SEEDS=20260718 \
EPOCHS=2 \
PATIENCE=2 \
bash code/ultra/18_downstream_validation/run_step18_experiments.sh
```

Then launch the primary matched experiment:

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/18_downstream_validation/run_step18_experiments.ps1 `
  -ManifestRun step18_final_20260718
```

Bash:

```bash
CONDA_ENV=base \
MANIFEST_RUN=step18_final_20260718 \
EXPERIMENT_GROUPS=real_only,traditional,copy_paste,step13 \
SEEDS=20260718,20260719,20260720 \
bash code/ultra/18_downstream_validation/run_step18_experiments.sh
```

Use `RESUME=1` on Bash or `-Resume` on PowerShell to skip completed group/seed
runs.

The default segmentation model is a compact full-volume 3D U-Net with Dice plus
focal loss, mixed precision, early stopping, and a validation-selected probability
threshold. It is identical across all groups. Online augmentation is disabled in
the primary analysis, and every group receives the same 64 optimizer steps per
epoch so gains cannot be explained only by a larger manifest producing more
updates.

## Outputs

Each group/seed run writes:

```text
outputs/<run>/<group>/seed_<seed>/
  best.pt
  run_config.json
  training_history.json
  segmentation_metrics.csv
  evaluation_summary.json
  evaluation_report.md
```

The combined analysis writes:

```text
evaluation/<run>/
  group_summary.csv
  provenance_summary.csv
  statistical_tests.json
  step18_report.md
  downstream_comparison.png
```

## Metrics and Statistics

Primary metrics:

```text
Dice
lesion recall / sensitivity
precision
HD95
small-lesion connected-component recall
large-lesion Dice
```

Small-lesion recall uses connected components up to 1000 mm3 and requires at
least 10% component overlap. HD95 is computed with physical voxel spacing.

Statistical comparisons use `real_only` as the default reference. Repeated seeds
are averaged within each test subject before a paired sign-flip test, so random
seeds are not incorrectly counted as independent patients. Bootstrap confidence
intervals are included for group means and paired differences. Raw and
Holm-adjusted two-sided p-values are written to `statistical_tests.json`.

## Recommended Decision Rule

Promote synthetic augmentation only when `real + synthetic` improves Dice and
small-lesion recall over `real_only` across seeds, and also compares favorably
with traditional augmentation and copy-paste. Report negative or mixed results
without changing the held-out split after inspection.
