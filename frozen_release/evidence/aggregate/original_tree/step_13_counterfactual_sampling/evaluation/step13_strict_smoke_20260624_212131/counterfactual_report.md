# Step 13 Counterfactual Evaluation

- created_at: 2026-06-24T21:21:54
- sample_dir: `code\step_13_counterfactual_sampling\samples\step13_strict_smoke_20260624_212131`
- pairwise_comparisons: 8

## Primary Test

The main test is `same_foreground_different_lesion`: foreground/anatomy is fixed and only the lesion channel changes.

## same_foreground_different_lesion

- count: 6
- lesion_union_abs_change: 0.289643
- nonlesion_foreground_abs_change: 0.111165
- nonlesion_interior_abs_change: 0.105448
- nonlesion_boundary_abs_change: 0.123766
- localization_ratio: 2.593363
- interior_localization_ratio: 2.977573
- boundary_to_interior_ratio: 1.350841
- lesion_focus_fraction: 0.131131
- lesion_vs_interior_change_fraction: 0.195746
- lesion_union_fraction_of_foreground: 0.054320

## same_lesion_different_foreground

- count: 2
- lesion_union_abs_change: 0.000764
- nonlesion_foreground_abs_change: 0.000405
- nonlesion_interior_abs_change: 0.000278
- nonlesion_boundary_abs_change: 0.000609
- localization_ratio: 1.890142
- interior_localization_ratio: 2.751860
- boundary_to_interior_ratio: 2.211340
- lesion_focus_fraction: 0.078372
- lesion_vs_interior_change_fraction: 0.166681
- lesion_union_fraction_of_foreground: 0.045707

## Interpretation Flags

- lesion_change_exceeds_nonlesion_change: True
- lesion_change_exceeds_nonlesion_interior_change: True
- focus_exceeds_volume_fraction: True
- boundary_change_is_present: True

A scientifically useful result should have localization_ratio > 1, interior_localization_ratio > 1, and lesion_focus_fraction greater than the lesion volume fraction.
If boundary_change_is_present is true, report that visual differences are not perfectly localized and include boundary/global residuals.
Use this as synthetic counterfactual evidence only, not real causal evidence.
