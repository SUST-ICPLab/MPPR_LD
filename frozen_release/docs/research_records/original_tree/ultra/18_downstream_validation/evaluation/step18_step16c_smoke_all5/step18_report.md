# Step18 Downstream Validation Summary

Reference group: `real_only`

Seed repetitions are averaged within subject before paired sign-flip tests.

| Group | Dice | Recall | Precision | HD95 | Small-lesion recall | Large-lesion Dice |
|---|---:|---:|---:|---:|---:|---:|
| real_only | 0.2269 | 0.7672 | 0.1914 | 32.7160 | 0.9370 | 0.4953 |
| copy_paste | 0.2023 | 0.8233 | 0.1540 | 29.0047 | 0.9941 | 0.4451 |
| step13 | 0.1969 | 0.9007 | 0.1441 | 30.7877 | 0.9949 | 0.4332 |
| step16c | 0.2186 | 0.8163 | 0.1715 | 31.5319 | 0.9876 | 0.4799 |
| traditional | 0.2541 | 0.6206 | 0.2423 | 26.3883 | 0.7740 | 0.5375 |

## Paired Comparisons

- `copy_paste` vs `real_only` Dice: mean difference -0.0245, 95% CI [-0.0377, -0.0124], p=3.052e-05, Holm-adjusted p=0.0007324.
- `step13` vs `real_only` Dice: mean difference -0.0300, 95% CI [-0.0461, -0.0150], p=3.052e-05, Holm-adjusted p=0.0007324.
- `step16c` vs `real_only` Dice: mean difference -0.0083, 95% CI [-0.0197, 0.0014], p=0.1626, Holm-adjusted p=0.813.
- `traditional` vs `real_only` Dice: mean difference 0.0272, 95% CI [0.0064, 0.0502], p=0.0329, Holm-adjusted p=0.375.

## Generator-exposure Subgroups

`generator_val` cases were excluded from generator gradients but used for generator checkpoint selection. `generator_unseen` cases were absent from the 78-case generator dataset.

- `real_only` / `generator_unseen` (n=4): Dice=0.2715, recall=0.8919, HD95=34.6323.
- `real_only` / `generator_val` (n=12): Dice=0.2120, recall=0.7256, HD95=32.0773.
- `copy_paste` / `generator_unseen` (n=4): Dice=0.2528, recall=0.9437, HD95=22.1102.
- `copy_paste` / `generator_val` (n=12): Dice=0.1855, recall=0.7832, HD95=31.3029.
- `step13` / `generator_unseen` (n=4): Dice=0.2456, recall=0.9809, HD95=23.8179.
- `step13` / `generator_val` (n=12): Dice=0.1806, recall=0.8739, HD95=33.1109.
- `step16c` / `generator_unseen` (n=4): Dice=0.2692, recall=0.9517, HD95=31.8316.
- `step16c` / `generator_val` (n=12): Dice=0.2017, recall=0.7712, HD95=31.4320.
- `traditional` / `generator_unseen` (n=4): Dice=0.2998, recall=0.7856, HD95=18.9650.
- `traditional` / `generator_val` (n=12): Dice=0.2388, recall=0.5656, HD95=28.8627.
