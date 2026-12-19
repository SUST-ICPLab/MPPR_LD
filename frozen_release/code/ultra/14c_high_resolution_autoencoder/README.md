# Step 14C: high-resolution autoencoder ablation

This independent ablation tests whether the current
`1x128^3 -> 8x16^3 -> 1x128^3` autoencoder contract removes high-frequency
brain and lesion-boundary information. It must not silently replace old
Step14B/Step16 artifacts.

## Experimental arms

| arm | contract | purpose |
|---|---|---|
| `lowres_control` | `8x16^3` | current spatially compressed control |
| `highres_c1_capacity_matched` | `1x32^3` | optional capacity-matched test: same 32,768 latent scalars as control |
| `highres_c4_s32` | `4x32^3` | practical candidate; four times the latent scalar capacity |

All arms keep fixed the Step18 subject split, crop/pad, percentile
normalization, loss terms and weights, optimizer, seed, batch size,
early-stopping policy, deterministic `mu` reconstruction, and test subjects.
The `c1` arm strengthens causal interpretation: improvement without more
latent scalars implicates spatial resolution. The `c4` arm is the practical
engineering candidate and tests the benefit of extra capacity as well.

The fixed manifest must contain 56 train, 10 validation, and 16 test subjects:

```text
code/ultra/18_downstream_validation/datasets/step18_final/holdout/subject_split.csv
```

## Correct order

1. Train control and candidate from scratch; do not warm-start one arm from the
   other, and do not use test metrics for early stopping.
2. Evaluate each best checkpoint once on the fixed test split using `mu`.
3. Run the paired summary, which joins identical subject IDs and reports paired
   bootstrap confidence intervals for candidate-minus-control deltas.
4. Inspect the report and export latents only when the gate is `PASS`.
5. If promoted, retrain diffusion from scratch for the new `4x32^3` contract;
   the old `8x16^3` diffusion checkpoint is incompatible.

## Linux / CUDA

Primary two-arm experiment:

```bash
ARMS=lowres_control,highres_c4_s32 \
EPOCHS=100 PATIENCE=20 BATCH_SIZE=1 BASE_CHANNELS=24 \
SEED=20260721 DEVICE=cuda RESUME=1 \
bash code/ultra/14c_high_resolution_autoencoder/run_14c_ablation.sh
```

Capacity-matched interpretation (three arms):

```bash
ARMS=lowres_control,highres_c1_capacity_matched,highres_c4_s32 \
EPOCHS=100 PATIENCE=20 BATCH_SIZE=1 BASE_CHANNELS=24 \
SEED=20260721 DEVICE=cuda RESUME=1 \
bash code/ultra/14c_high_resolution_autoencoder/run_14c_ablation.sh
```

With `RESUME=1`, existing `best.pt` and evaluation CSV files are skipped. Set
`FORCE=1` to deliberately overwrite them. Single-arm wrappers are also
available as `run_train_highres_autoencoder.*` and
`run_evaluate_highres_autoencoder.*`.

## PowerShell

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/14c_high_resolution_autoencoder/run_14c_ablation.ps1 `
  -Arms lowres_control,highres_c4_s32 `
  -Epochs 100 -Patience 20 -BatchSize 1 -BaseChannels 24 -Device cuda
```

Add `highres_c1_capacity_matched` to `-Arms` for the capacity-matched arm.

## Outputs

Training writes `best.pt`, `best_lesion.pt`, `run_config.json`,
`training_history.json`, and `training_summary.json` under
`outputs/<run>/`. Evaluation writes `reconstruction_metrics.csv`,
`evaluation_summary.json`, `evaluation_report.md`,
`real_vs_reconstruction.png`, and test reconstruction NIfTIs under
`evaluation/<run>_test/`.

The paired comparison is under `evaluation/ablation_c4_vs_control/` (and,
when requested, `ablation_c1_vs_control/`):

```text
ablation_summary.json
ablation_report.md
paired_case_differences.csv
GATE_PASS.txt
```

The gate requires global MAE non-inferior within 5%, gradient-energy ratio
closer to 1, lesion-boundary error non-worse, lesion contrast ratio closer to 1,
at least one edge metric strictly better, and all required metrics present.
Ratios are not rewarded for becoming arbitrarily large.

## Export after a passing gate

Only after the high-resolution candidate report says `PASS`:

```bash
CHECKPOINT=code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c4_s32/best.pt \
GATE_SUMMARY=code/ultra/14c_high_resolution_autoencoder/evaluation/ablation_c4_vs_control/ablation_summary.json \
OUTPUT_DIR=code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c4_s32_reencoded_latents \
SPLITS=train,val,test DEVICE=cuda BATCH_SIZE=1 \
bash code/ultra/14c_high_resolution_autoencoder/run_export_highres_latents.sh
```

PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File code/ultra/14c_high_resolution_autoencoder/run_export_highres_latents.ps1 `
  -Checkpoint code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c4_s32/best.pt `
  -GateSummary code/ultra/14c_high_resolution_autoencoder/evaluation/ablation_c4_vs_control/ablation_summary.json `
  -OutputDir code/ultra/14c_high_resolution_autoencoder/outputs/step14c_highres_c4_s32_reencoded_latents `
  -Device cuda -BatchSize 1
```

The export contains deterministic `mu` latents, subject/split metadata, and
channel normalization statistics fit on train subjects only. It records that
downstream diffusion must be retrained for the new contract.

## Limitations

The `c4` arm changes both spatial resolution and total bottleneck capacity, so
it is an engineering ablation rather than a pure resolution-only proof. Use
the optional `c1` arm for the stronger resolution claim. One seed and 16 test
subjects provide a mechanistic signal, not a definitive population-level
claim; repeat with additional seeds before a final paper-level conclusion.
