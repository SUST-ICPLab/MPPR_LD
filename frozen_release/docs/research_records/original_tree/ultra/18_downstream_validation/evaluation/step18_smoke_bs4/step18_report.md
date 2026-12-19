# Step18 Downstream Validation Summary

Reference group: `real_only`

Seed repetitions are averaged within subject before paired sign-flip tests.

| Group | Dice | Recall | Precision | HD95 | Small-lesion recall | Large-lesion Dice |
|---|---:|---:|---:|---:|---:|---:|
| real_only | 0.2269 | 0.7672 | 0.1914 | 32.7160 | 0.9370 | 0.4953 |

## Paired Comparisons


## Generator-exposure Subgroups

`generator_val` cases were excluded from generator gradients but used for generator checkpoint selection. `generator_unseen` cases were absent from the 78-case generator dataset.

- `real_only` / `generator_unseen` (n=4): Dice=0.2715, recall=0.8919, HD95=34.6323.
- `real_only` / `generator_val` (n=12): Dice=0.2120, recall=0.7256, HD95=32.0773.
