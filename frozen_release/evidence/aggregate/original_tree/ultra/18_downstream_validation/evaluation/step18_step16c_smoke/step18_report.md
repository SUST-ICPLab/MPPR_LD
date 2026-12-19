# Step18 Downstream Validation Summary

Reference group: `real_only`

Seed repetitions are averaged within subject before paired sign-flip tests.

| Group | Dice | Recall | Precision | HD95 | Small-lesion recall | Large-lesion Dice |
|---|---:|---:|---:|---:|---:|---:|
| real_only | 0.2269 | 0.7672 | 0.1914 | 32.7160 | 0.9370 | 0.4953 |
| step16c | 0.2186 | 0.8163 | 0.1715 | 31.5319 | 0.9876 | 0.4799 |

## Paired Comparisons

- `step16c` vs `real_only` Dice: mean difference -0.0083, 95% CI [-0.0197, 0.0011], p=0.1626, Holm-adjusted p=0.4878.

## Generator-exposure Subgroups

`generator_val` cases were excluded from generator gradients but used for generator checkpoint selection. `generator_unseen` cases were absent from the 78-case generator dataset.

- `real_only` / `generator_unseen` (n=4): Dice=0.2715, recall=0.8919, HD95=34.6323.
- `real_only` / `generator_val` (n=12): Dice=0.2120, recall=0.7256, HD95=32.0773.
- `step16c` / `generator_unseen` (n=4): Dice=0.2692, recall=0.9517, HD95=31.8316.
- `step16c` / `generator_val` (n=12): Dice=0.2017, recall=0.7712, HD95=31.4320.
