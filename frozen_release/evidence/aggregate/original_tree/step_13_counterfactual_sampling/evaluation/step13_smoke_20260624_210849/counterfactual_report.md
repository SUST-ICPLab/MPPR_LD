# Step 13 Counterfactual Evaluation

- created_at: 2026-06-24T21:08:59
- sample_dir: `code\step_13_counterfactual_sampling\samples\step13_smoke_20260624_210849`
- pairwise_comparisons: 3

## Primary Test

The main test is `same_foreground_different_lesion`: foreground/anatomy is fixed and only the lesion channel changes.

## same_foreground_different_lesion

- count: 3
- lesion_union_abs_change: 0.267780
- nonlesion_foreground_abs_change: 0.116256
- localization_ratio: 2.276207
- lesion_focus_fraction: 0.113718
- lesion_union_fraction_of_foreground: 0.054320

## Interpretation Flags

- lesion_change_exceeds_nonlesion_change: True
- focus_exceeds_volume_fraction: True

A scientifically useful result should have localization_ratio > 1 and lesion_focus_fraction greater than the lesion volume fraction.
Use this as synthetic counterfactual evidence only, not real causal evidence.
