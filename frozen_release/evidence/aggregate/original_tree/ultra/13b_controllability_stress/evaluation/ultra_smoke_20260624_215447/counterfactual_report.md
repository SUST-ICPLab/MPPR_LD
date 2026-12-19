# Step 13 Counterfactual Evaluation

- created_at: 2026-06-24T21:55:27
- sample_dir: `code\ultra\samples\ultra_smoke_20260624_215447`
- pairwise_comparisons: 24

## Primary Test

The main test is `same_foreground_different_lesion`: foreground/anatomy is fixed and only the lesion channel changes.

## same_foreground_different_lesion

- count: 20
- lesion_union_abs_change: 0.160884
- nonlesion_foreground_abs_change: 0.038848
- nonlesion_interior_abs_change: 0.033835
- nonlesion_boundary_abs_change: 0.048100
- localization_ratio: 3.394329
- interior_localization_ratio: 4.062730
- boundary_to_interior_ratio: 1.496123
- lesion_focus_fraction: 0.253749
- lesion_vs_interior_change_fraction: 0.299865
- lesion_union_fraction_of_foreground: 0.089669

## same_lesion_different_foreground

- count: 4
- lesion_union_abs_change: 0.209807
- nonlesion_foreground_abs_change: 0.033484
- nonlesion_interior_abs_change: 0.027294
- nonlesion_boundary_abs_change: 0.042811
- localization_ratio: 5.897171
- interior_localization_ratio: 7.229494
- boundary_to_interior_ratio: 1.565325
- lesion_focus_fraction: 0.129602
- lesion_vs_interior_change_fraction: 0.166813
- lesion_union_fraction_of_foreground: 0.061578

## Interpretation Flags

- lesion_change_exceeds_nonlesion_change: True
- lesion_change_exceeds_nonlesion_interior_change: True
- focus_exceeds_volume_fraction: True
- boundary_change_is_present: True

A scientifically useful result should have localization_ratio > 1, interior_localization_ratio > 1, and lesion_focus_fraction greater than the lesion volume fraction.
If boundary_change_is_present is true, report that visual differences are not perfectly localized and include boundary/global residuals.
Use this as synthetic counterfactual evidence only, not real causal evidence.
