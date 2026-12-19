# Traditional Augmentation QC Report

This report checks whether paired image/mask augmentation produced scientifically usable baseline samples.

## QC Thresholds

- lesion_volume_ratio: 0.65 to 1.35
- image_std_ratio: 0.35 to 3.0
- finite_ratio >= 1.0

## Summary

- total_augmented_samples: 164
- qc_pass: 160
- qc_fail: 4

## Issue Counts

- lesion_volume_ratio_out_of_range: 4

## Failed Samples

- subject=290 variant=1 issues=lesion_volume_ratio_out_of_range volume_ratio=1.430 std_ratio=1.037
- subject=310 variant=1 issues=lesion_volume_ratio_out_of_range volume_ratio=1.390 std_ratio=1.015
- subject=370 variant=2 issues=lesion_volume_ratio_out_of_range volume_ratio=0.594 std_ratio=0.991
- subject=378 variant=2 issues=lesion_volume_ratio_out_of_range volume_ratio=1.357 std_ratio=1.066
