# Step18 Downstream Validation Summary

Reference group: `real_only`

Seed repetitions are averaged within subject before paired sign-flip tests.

| Group | Dice | Recall | Precision | HD95 | Small-lesion recall | Large-lesion Dice |
|---|---:|---:|---:|---:|---:|---:|
| real_only | 0.3108 | 0.6951 | 0.3009 | 21.8134 | 0.7179 | 0.5703 |
| copy_paste | 0.2871 | 0.7934 | 0.2450 | 27.6594 | 0.8159 | 0.5867 |
| step13 | 0.2655 | 0.7282 | 0.2485 | 24.6773 | 0.7639 | 0.5297 |
| step16c | 0.3083 | 0.5548 | 0.3555 | 20.6426 | 0.5678 | 0.5100 |
| traditional | 0.3100 | 0.6656 | 0.3077 | 21.5197 | 0.6888 | 0.5766 |

## Paired Comparisons

- `copy_paste` vs `real_only` Dice: mean difference -0.0237, 95% CI [-0.0484, 0.0031], p=0.101, Holm-adjusted p=1.
- `step13` vs `real_only` Dice: mean difference -0.0453, 95% CI [-0.0692, -0.0189], p=0.006287, Holm-adjusted p=0.1069.
- `step16c` vs `real_only` Dice: mean difference -0.0025, 95% CI [-0.0413, 0.0356], p=0.9046, Holm-adjusted p=1.
- `traditional` vs `real_only` Dice: mean difference -0.0008, 95% CI [-0.0220, 0.0249], p=0.9557, Holm-adjusted p=1.

## Generator-exposure Subgroups

`generator_val` cases were excluded from generator gradients but used for generator checkpoint selection. `generator_unseen` cases were absent from the 78-case generator dataset.

- `real_only` / `generator_unseen` (n=4): Dice=0.4119, recall=0.7659, HD95=14.2590.
- `real_only` / `generator_val` (n=12): Dice=0.2771, recall=0.6715, HD95=24.3315.
- `copy_paste` / `generator_unseen` (n=4): Dice=0.3677, recall=0.8890, HD95=18.2170.
- `copy_paste` / `generator_val` (n=12): Dice=0.2602, recall=0.7615, HD95=30.8069.
- `step13` / `generator_unseen` (n=4): Dice=0.3311, recall=0.7528, HD95=18.1017.
- `step13` / `generator_val` (n=12): Dice=0.2436, recall=0.7200, HD95=26.8692.
- `step16c` / `generator_unseen` (n=4): Dice=0.4131, recall=0.6287, HD95=13.0860.
- `step16c` / `generator_val` (n=12): Dice=0.2734, recall=0.5302, HD95=23.1614.
- `traditional` / `generator_unseen` (n=4): Dice=0.3895, recall=0.8045, HD95=15.0931.
- `traditional` / `generator_val` (n=12): Dice=0.2836, recall=0.6193, HD95=23.6619.
