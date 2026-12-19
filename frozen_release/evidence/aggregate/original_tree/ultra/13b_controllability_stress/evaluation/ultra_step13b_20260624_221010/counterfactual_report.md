# Step 13 Counterfactual Evaluation

- created_at: 2026-06-24T22:24:13
- sample_dir: `code/ultra/13b_controllability_stress/samples/ultra_step13b_20260624_221010`
- pairwise_comparisons: 672

## Primary Test

The main test is `same_foreground_different_lesion`: foreground/anatomy is fixed and only the lesion channel changes.

## same_foreground_different_lesion

- count: 624
- lesion_union_abs_change: 0.298879
- nonlesion_foreground_abs_change: 0.074584
- nonlesion_interior_abs_change: 0.064321
- nonlesion_boundary_abs_change: 0.094071
- localization_ratio: 4.671872
- interior_localization_ratio: 5.697375
- boundary_to_interior_ratio: 1.616073
- lesion_focus_fraction: 0.375175
- lesion_vs_interior_change_fraction: 0.466013
- lesion_union_fraction_of_foreground: 0.137087

## same_lesion_different_foreground

- count: 48
- lesion_union_abs_change: 0.065189
- nonlesion_foreground_abs_change: 0.025265
- nonlesion_interior_abs_change: 0.022401
- nonlesion_boundary_abs_change: 0.029527
- localization_ratio: 2.074422
- interior_localization_ratio: 2.353358
- boundary_to_interior_ratio: 1.274536
- lesion_focus_fraction: 0.141745
- lesion_vs_interior_change_fraction: 0.201049
- lesion_union_fraction_of_foreground: 0.094766

## Interpretation Flags

- lesion_change_exceeds_nonlesion_change: True
- lesion_change_exceeds_nonlesion_interior_change: True
- focus_exceeds_volume_fraction: True
- boundary_change_is_present: True

A scientifically useful result should have localization_ratio > 1, interior_localization_ratio > 1, and lesion_focus_fraction greater than the lesion volume fraction.
If boundary_change_is_present is true, report that visual differences are not perfectly localized and include boundary/global residuals.
Use this as synthetic counterfactual evidence only, not real causal evidence.
