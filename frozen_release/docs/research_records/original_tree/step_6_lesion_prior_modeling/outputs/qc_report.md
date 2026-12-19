# Step 6 QC Report

This report lists cases that deserve attention before lesion-conditioned generation.

## Thresholds

- very_large_lesion: >= 100.0 ml
- high_lesion_number: >= 50
- min_component_volume_mm3: 10.0 mm3

## Summary

- component_filter_summary: 1
- high_lesion_number: 2
- large_single_component: 3
- many_small_components_filtered: 1
- very_large_lesion: 12

## Flagged Items

- [WARN] very_large_lesion | subject=010 | value=131.928 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [WARN] very_large_lesion | subject=014 | value=149.262 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [WARN] very_large_lesion | subject=015 | value=124.31 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [WARN] very_large_lesion | subject=062 | value=127.976 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [WARN] high_lesion_number | subject=064 | value=54 | Filtered lesion number >= 50; may indicate fragmented multifocal mask.
- [WARN] high_lesion_number | subject=069 | value=81 | Filtered lesion number >= 50; may indicate fragmented multifocal mask.
- [WARN] very_large_lesion | subject=072 | value=350.996 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [WARN] very_large_lesion | subject=101 | value=152.831 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [WARN] very_large_lesion | subject=105 | value=227.991 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [WARN] very_large_lesion | subject=109 | value=381.138 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [REVIEW] large_single_component | subject=109 | value=381.138 | Large lesion is one connected component; likely diffuse injury, but verify visually.
- [WARN] very_large_lesion | subject=234 | value=291.672 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [INFO] many_small_components_filtered | subject=264 | value=35 | Many tiny connected components were excluded from lesion_number.
- [WARN] very_large_lesion | subject=305 | value=412.12 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [REVIEW] large_single_component | subject=305 | value=412.12 | Large lesion is one connected component; likely diffuse injury, but verify visually.
- [WARN] very_large_lesion | subject=306 | value=273.952 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [REVIEW] large_single_component | subject=306 | value=273.952 | Large lesion is one connected component; likely diffuse injury, but verify visually.
- [WARN] very_large_lesion | subject=002 | value=207.437 | Lesion volume >= 100.0 ml; inspect before using as ordinary large lesion.
- [INFO] component_filter_summary | subject=ALL | value=46 | Components smaller than 10.0 mm3 are retained in component CSV but excluded from prior lesion_number.
