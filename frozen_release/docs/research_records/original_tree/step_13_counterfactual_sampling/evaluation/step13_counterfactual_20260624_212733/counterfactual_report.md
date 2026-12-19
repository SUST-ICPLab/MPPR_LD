# Step 13 Counterfactual Evaluation

- created_at: 2026-06-24T21:29:19
- sample_dir: `code/step_13_counterfactual_sampling/samples/step13_counterfactual_20260624_212733`
- pairwise_comparisons: 32

## Primary Test

The main test is `same_foreground_different_lesion`: foreground/anatomy is fixed and only the lesion channel changes.

## same_foreground_different_lesion

- count: 24
- lesion_union_abs_change: 0.298490
- nonlesion_foreground_abs_change: 0.110289
- nonlesion_interior_abs_change: 0.105524
- nonlesion_boundary_abs_change: 0.120922
- localization_ratio: 2.732578
- interior_localization_ratio: 3.225733
- boundary_to_interior_ratio: 1.427251
- lesion_focus_fraction: 0.138666
- lesion_vs_interior_change_fraction: 0.209378
- lesion_union_fraction_of_foreground: 0.054320

## same_lesion_different_foreground

- count: 8
- lesion_union_abs_change: 0.000910
- nonlesion_foreground_abs_change: 0.000425
- nonlesion_interior_abs_change: 0.000300
- nonlesion_boundary_abs_change: 0.000625
- localization_ratio: 2.144823
- interior_localization_ratio: 3.005388
- boundary_to_interior_ratio: 2.108267
- lesion_focus_fraction: 0.083309
- lesion_vs_interior_change_fraction: 0.172509
- lesion_union_fraction_of_foreground: 0.045707

## Interpretation Flags

- lesion_change_exceeds_nonlesion_change: True
- lesion_change_exceeds_nonlesion_interior_change: True
- focus_exceeds_volume_fraction: True
- boundary_change_is_present: True

A scientifically useful result should have localization_ratio > 1, interior_localization_ratio > 1, and lesion_focus_fraction greater than the lesion volume fraction.
If boundary_change_is_present is true, report that visual differences are not perfectly localized and include boundary/global residuals.
Use this as synthetic counterfactual evidence only, not real causal evidence.
