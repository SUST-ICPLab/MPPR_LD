# Step18 Downstream Validation Summary

Reference group: `real_only`

Seed repetitions are averaged within subject before paired sign-flip tests.

| Group | Dice | Recall | Precision | HD95 | Small-lesion recall | Large-lesion Dice |
|---|---:|---:|---:|---:|---:|---:|
| real_only | 0.2008 | 0.8538 | 0.1500 | 29.5608 | 0.9898 | 0.4416 |

## Paired Comparisons


## Generator-exposure Subgroups

`generator_val` cases were excluded from generator gradients but used for generator checkpoint selection. `generator_unseen` cases were absent from the 78-case generator dataset.

- `real_only` / `generator_unseen` (n=4): Dice=0.2467, recall=0.9673, HD95=23.1737.
- `real_only` / `generator_val` (n=12): Dice=0.1854, recall=0.8159, HD95=31.6899.
