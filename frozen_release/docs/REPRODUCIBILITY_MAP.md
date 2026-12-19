[Final frozen status](FINAL_STATUS_ZH.md) · [Original-to-release path mapping](EVIDENCE_PATH_MAP.md)

# Reproducibility map

## Pipeline chronology

| Phase | Location | Role |
|---|---|---|
| Steps 6–7 | `code/step_6_*`, `code/step_7_*` | lesion prior and classical baselines |
| Steps 8–9 | `code/step_8_*`, `code/step_9_*` | 3D VAE and latent diffusion baseline |
| Steps 10–13 | `code/step_10_*` through `code/step_13_*` | lesion/anatomy conditioning and counterfactual control |
| Steps 14A–14D | `code/ultra/14*` | image/AE diagnosis and high-resolution latent representation |
| Steps 15–16B | `code/ultra/15_*`, `16_*`, `16b_*` | anatomy conditioning and 64³ latent generation |
| Step16C | `code/ultra/16c_multiscale_latent_diffusion` | final successful multiscale generator |
| Step16D | `code/ultra/16d_formal_synthetic_export` | frozen train-only synthetic export |
| Step18 | `code/ultra/18_downstream_validation` | historical locked downstream evaluation |
| Step19A–G | `code/ultra/19*` | external pretraining, multiscale/refiner ablations, and negative-result closure |
| Step20 | `code/ultra/20_generation_parameter_evaluation` | frozen Step16C parameter sensitivity and 224-sample export |
| Step21 | `code/ultra/21_top_journal_validation` | internal journal-grade supplemental audits |

## Recommended reproduction order

1. Prepare locally governed data and manifests; do not copy patient-level tables from this repository.
2. Reproduce the Step14D high-resolution autoencoder and verify its checkpoint SHA256.
3. Follow Step16C Phase A dataset/support audits.
4. Train and gate both Step16C Stage1 seeds, then perform train-only cross-fitting.
5. Train/gate both Stage2 seeds and apply the frozen selection rule.
6. Register any one-time test protocol before reading test data. Never tune after test access.
7. Use Step16D/Step20 only with frozen Step16C checkpoints and sampling parameters.
8. Run Step21 train/validation-only audits and compile the final supplement.

## Authoritative final records

- `docs/research_records/original_tree/ultra/14c_high_resolution_autoencoder/STEP14C_HANDOFF_ZH_STEP21_FINAL_RESULTS_ADDENDUM.md`
- `evidence/aggregate/original_tree/ultra/21_top_journal_validation/evaluation/step21_step16c_scope/STEP16C_EVALUATION_SCOPE.json`
- `evidence/aggregate/original_tree/ultra/21_top_journal_validation/evaluation/step21_step16c_internal_supplement_complete/STEP16C_INTERNAL_SUPPLEMENT_COMPLETE.json`

## Non-reproducible without governed assets

Training and inference require the original MRI cohorts and frozen checkpoints, neither of which is public in this snapshot. Aggregate result files are evidence records, not substitutes for raw data or weights.
