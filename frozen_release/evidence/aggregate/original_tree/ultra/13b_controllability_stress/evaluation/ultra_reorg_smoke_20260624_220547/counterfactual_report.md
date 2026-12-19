# Step 13 Counterfactual Evaluation

- created_at: 2026-06-24T22:06:10
- sample_dir: `code\ultra\13b_controllability_stress\samples\ultra_reorg_smoke_20260624_220547`
- pairwise_comparisons: 8

## Primary Test

The main test is `same_foreground_different_lesion`: foreground/anatomy is fixed and only the lesion channel changes.

## same_foreground_different_lesion

- count: 6
- lesion_union_abs_change: 0.070603
- nonlesion_foreground_abs_change: 0.027924
- nonlesion_interior_abs_change: 0.026871
- nonlesion_boundary_abs_change: 0.030254
- localization_ratio: 2.732147
- interior_localization_ratio: 3.137328
- boundary_to_interior_ratio: 1.398587
- lesion_focus_fraction: 0.012006
- lesion_vs_interior_change_fraction: 0.020518
- lesion_union_fraction_of_foreground: 0.004655

## same_lesion_different_foreground

- count: 2
- lesion_union_abs_change: 0.105320
- nonlesion_foreground_abs_change: 0.037944
- nonlesion_interior_abs_change: 0.031013
- nonlesion_boundary_abs_change: 0.048530
- localization_ratio: 2.820695
- interior_localization_ratio: 3.382164
- boundary_to_interior_ratio: 1.568420
- lesion_focus_fraction: 0.007828
- lesion_vs_interior_change_fraction: 0.016506
- lesion_union_fraction_of_foreground: 0.003832

## Interpretation Flags

- lesion_change_exceeds_nonlesion_change: True
- lesion_change_exceeds_nonlesion_interior_change: True
- focus_exceeds_volume_fraction: True
- boundary_change_is_present: True

A scientifically useful result should have localization_ratio > 1, interior_localization_ratio > 1, and lesion_focus_fraction greater than the lesion volume fraction.
If boundary_change_is_present is true, report that visual differences are not perfectly localized and include boundary/global residuals.
Use this as synthetic counterfactual evidence only, not real causal evidence.
