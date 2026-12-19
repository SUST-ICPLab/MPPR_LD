"""Training-only diversity interval; original quality gates are unchanged.

Use a fixed one-percentage-point inset from the original [0.95, 1.05]
whole-volume screen. This permits spatial redistribution of differences;
it does not establish semantic or distribution-wide diversity preservation.
"""
import torch

LOWER = .96
UPPER = 1.04


def diversity_statistics(first, second, baseline_first, baseline_second):
    if first.shape != second.shape or first.shape != baseline_first.shape or first.shape != baseline_second.shape:
        raise ValueError('Variant shapes differ')
    reference = (baseline_first-baseline_second).detach().abs().mean()
    if not torch.isfinite(reference) or reference <= 1e-8:
        raise ValueError('Baseline diversity must be finite and nondegenerate')
    ratio = (first-second).abs().mean()/reference
    if not torch.isfinite(ratio):
        raise ValueError('Nonfinite diversity ratio')
    return ratio


def diversity_loss(first, second, baseline_first, baseline_second, gate):
    # Protected outputs are already fixed by the adapter. Include the full
    # volume, matching the original diversity statistic without training on
    # any evaluation contour or patient-level routing.
    if gate.shape != first.shape:
        raise ValueError('Gate shape differs')
    ratio = diversity_statistics(first, second, baseline_first, baseline_second)
    return torch.relu(LOWER-ratio)+torch.relu(ratio-UPPER)
